"""Compare configurations on the dev split, question by question, and log every trial.

* A trial is the current configuration plus a few named overrides (``config/experiments.yaml``).
* LLM replies are cached by exact request, so a trial only pays for the calls it changes, a stopped
  run continues where it was, and unchanged calls cannot differ by chance.
* Results are paired per question and tested with the exact McNemar test.
* A dev winner gets one run on the gate split. Only a pass can be promoted, and a promotion only
  adds an entry to ``config/promoted.yaml``, so it can be rolled back.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from legalrag.config import LLMConfig, Settings, VerifierConfig, merge_settings, read_promotions
from legalrag.errors import ConfigError
from legalrag.eval.golden import GoldenSet, Split
from legalrag.generation.llm_client import ChatClient, LLMResult, StructuredClient
from legalrag.generation.prompts import PROMPT_VERSION
from legalrag.generation.structured import ANSWER_PROMPTS
from legalrag.generation.verified import CHECKS_VERSION
from legalrag.retrieval.rerank import Reranker
from legalrag.retrieval.rewrite import REWRITE_PROMPT_VERSION
from legalrag.verify.nli import Verifier
from legalrag.verify.relevance import RELEVANCE_PROMPTS
from legalrag.verify.subject import RULES_VERSION

TUNABLE = ("ingest", "retrieval", "rerank", "verifier", "answer")
ADDED_LATER = (
    ("verifier", "second_model"),
    ("verifier", "check_subject"),
    ("verifier", "judge_model"),
    ("verifier", "judge_min"),
    ("verifier", "judge_warns"),
    ("rerank", "blend"),
    ("answer", "exact_quotes"),
    ("answer", "second_look"),
)
BASELINE = "baseline"
Goal = Literal["accuracy", "safety", "label"]
MIN_RISKY_PER_RIGHT = 2  # a safety trial must remove at least this many risky answers per right one
MIN_LIFT = 2  # answers with a warning must be this many times as often not right as the others
MAX_RIGHT_LABELLED = 0.15  # a warning on everything warns of nothing


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    name: str
    why: str
    goal: Goal = "accuracy"
    overrides: dict[str, Any] = Field(alias="set")


def _check_known(overrides: dict[str, Any], known: dict[str, Any], where: str) -> None:
    """Pydantic ignores unknown keys, so a typo would silently test the baseline against itself."""
    for key, value in overrides.items():
        if key not in known:
            raise ConfigError(f"unknown setting {where}{key}")
        if isinstance(value, dict) and isinstance(known[key], dict):
            _check_known(value, known[key], f"{where}{key}.")


def load_trials(path: Path, group: str) -> list[Trial]:
    if not path.is_file():
        raise ConfigError(f"experiments file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if group not in raw:
        raise ConfigError(f"unknown experiment group '{group}'; choose from {', '.join(raw)}")
    try:
        return [Trial(name=name, **body) for name, body in raw[group].items()]
    except (TypeError, ValidationError) as exc:
        raise ConfigError(f"invalid trial in {path} [{group}]: {exc}") from exc


def apply_trial(settings: Settings, trial: Trial) -> Settings:
    for section in trial.overrides:
        if section not in TUNABLE:
            raise ConfigError(f"trial '{trial.name}' may only change {', '.join(TUNABLE)}")
    base = settings.model_dump()
    _check_known(trial.overrides, base, "")
    try:
        changed = Settings.model_validate(merge_settings(base, trial.overrides))
    except ValidationError as exc:
        raise ConfigError(f"trial '{trial.name}': {exc}") from exc
    if changed == settings:
        raise ConfigError(f"trial '{trial.name}' does not change anything")
    if changed.ingest != settings.ingest:  # other chunks need their own index, never the live one
        key = _digest(changed.ingest.model_dump(mode="json"))
        changed.paths.data_dir = settings.paths.data_dir / "experiments" / f"index-{key}"
    return changed


def _contains(whole: object, part: object) -> bool:
    if isinstance(whole, dict) and isinstance(part, dict):
        return all(k in whole and _contains(whole[k], v) for k, v in part.items())
    return whole == part


def open_trials(trials: Sequence[Trial], promotions: Sequence[dict[str, Any]]) -> list[Trial]:
    """Trials that are not part of the current settings yet, by name or inside a promoted bundle."""
    current: dict[str, Any] = {}
    for entry in promotions:
        current = merge_settings(current, entry["set"])
    names = {e["name"] for e in promotions}
    return [t for t in trials if t.name not in names and not _contains(current, t.overrides)]


def _digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def trial_key(
    settings: Settings,
    golden_hash: str,
    corpus_version: str,
    limit: int | None,
    split: Split = "dev",
) -> str:
    """Everything that can change a result; a finished trial with the same key is reused."""
    sections = {s: getattr(settings, s).model_dump(mode="json") for s in TUNABLE}
    for section, name in ADDED_LATER:  # still off: keep the keys of runs made before it existed
        if not sections[section][name]:
            del sections[section][name]
    return _digest(
        {
            "settings": sections,
            "embedding": settings.embedding.model_dump(mode="json"),
            "llm": llm_identity(settings.llm),
            "prompts": [
                ANSWER_PROMPTS[settings.answer.prompt],
                RELEVANCE_PROMPTS[settings.verifier.relevance_prompt],
                PROMPT_VERSION,
                REWRITE_PROMPT_VERSION,
                CHECKS_VERSION,
                *(
                    [RULES_VERSION]
                    if settings.verifier.check_subject or settings.answer.exact_quotes
                    else []
                ),
            ],
            "golden": golden_hash,
            "corpus": corpus_version,
            "limit": limit,
            **({} if split == "dev" else {"split": split}),
        }
    )


def llm_identity(cfg: LLMConfig) -> dict[str, Any]:
    identity = cfg.model_dump(mode="json")
    if not cfg.revision:  # keep the keys of runs made before revisions were tracked
        del identity["revision"]
    return identity


def split_only(golden: GoldenSet, split: Split, limit: int | None) -> GoldenSet:
    """One split's questions, never the sealed test split; ``limit`` is spread over all types."""
    if split == "test":
        raise ConfigError("experiments may not use the test split")
    questions = golden.for_split(split)
    if limit and limit < len(questions):
        questions = [questions[i * len(questions) // limit] for i in range(limit)]
    return golden.model_copy(update={"questions": questions})


def read_partial(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of a cache file; a line cut off when a run was stopped is skipped."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "key" in row and ("result" in row or "score" in row):
            yield row


class CachedLLM:
    """Replays a stored reply for an identical request. Replies keep their original latency."""

    def __init__(self, client: ChatClient, identity: dict[str, Any], path: Path) -> None:
        if not isinstance(client, StructuredClient):
            raise ConfigError("experiments need a client with JSON-schema output")
        self._chat: ChatClient = client
        self._client: StructuredClient = client
        self._identity = identity
        self._path = path
        self._stored: dict[str, dict[str, Any]] = {}
        self.calls = self.replayed = 0
        self.llm_ms = 0.0
        for row in read_partial(path):
            self._stored[row["key"]] = row["result"]

    def reset_counters(self) -> None:
        self.calls = self.replayed = 0
        self.llm_ms = 0.0

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        return self._chat.complete(messages)  # only used to warm the model up

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> LLMResult:
        # Property order matters to a schema-constrained model, so it is part of the key.
        request = json.dumps([self._identity, messages, schema], default=str)
        key = hashlib.sha256(request.encode("utf-8")).hexdigest()
        self.calls += 1
        if key in self._stored:
            self.replayed += 1
            result = LLMResult(**self._stored[key])
        else:
            result = self._client.complete_json(messages, schema)
            self._stored[key] = vars(result).copy()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps({"key": key, "result": self._stored[key]}) + "\n")
        self.llm_ms += result.latency_ms
        return result


class ScoreStore:
    """Reranker and entailment scores on disk: a trial recomputes only what it changed."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._stored: dict[str, float] = {}
        for row in read_partial(path):
            self._stored[row["key"]] = row["score"]

    def scores(
        self,
        identity: dict[str, Any],
        items: Sequence[Sequence[str]],
        compute: Callable[[list[int]], list[float]],
    ) -> list[float]:
        """Scores of ``items`` in order; ``compute`` gets the positions that are missing."""
        keys = [
            hashlib.sha256(json.dumps([identity, list(i)], sort_keys=True).encode()).hexdigest()
            for i in items
        ]
        missing = [i for i, key in enumerate(keys) if key not in self._stored]
        if missing:
            new = dict(zip((keys[i] for i in missing), compute(missing), strict=True))
            self._stored.update(new)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.writelines(json.dumps({"key": k, "score": s}) + "\n" for k, s in new.items())
        return [self._stored[key] for key in keys]


class CachedReranker:
    def __init__(self, inner: Reranker, store: ScoreStore, max_length: int) -> None:
        self._inner, self._store = inner, store
        self._identity = {"model": inner.name, "max_length": max_length}
        self.name = inner.name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return self._store.scores(
            self._identity,
            [(query, t) for t in texts],
            lambda missing: self._inner.score(query, [texts[i] for i in missing]),
        )


class CachedVerifier:
    def __init__(self, inner: Verifier, store: ScoreStore, cfg: VerifierConfig) -> None:
        self._inner, self._store = inner, store
        self._identity = {
            "model": inner.name, "max_length": cfg.max_length, "window": cfg.window_chars,
        }  # fmt: skip
        self.name = inner.name

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return self._store.scores(
            self._identity,
            pairs,
            lambda missing: self._inner.entailment([pairs[i] for i in missing]),
        )


# --------------------------------------------------------------------------- scoring


def is_right(record: dict[str, Any]) -> bool:
    """Delivered, every citation on a CUAD-labelled clause, and no condition cut off."""
    return bool(
        record["expected"] == "answer"
        and record["delivered"]
        and record["citations_total"] > 0
        and record["citations_supported"] == record["citations_total"]
        and record["cut_quotes"] == 0
    )


def is_risky(record: dict[str, Any]) -> bool:
    """Shown to the user although it should not have been, or not proven right by the labels."""
    return bool(record["delivered"] and not is_right(record))


def is_labelled(record: dict[str, Any]) -> bool:
    """Shown with a warning on at least one of its statements."""
    statements = record.get("statements") or ()
    return bool(record["delivered"] and any(s["kept"] and s.get("doubted") for s in statements))


@dataclass(frozen=True)
class Score:
    n: int
    answerable: int
    refusable: int
    shown: int
    right: int
    risky: int
    false_answers: int
    off_label: int
    cut_quotes: int
    hit: int
    llm_errors: int
    labelled: int = 0  # shown with a warning
    labelled_right: int = 0


def score(records: Sequence[dict[str, Any]]) -> Score:
    answer = [r for r in records if r["expected"] == "answer"]
    refuse = [r for r in records if r["expected"] == "abstain"]
    return Score(
        n=len(records),
        answerable=len(answer),
        refusable=len(refuse),
        shown=sum(r["delivered"] for r in records),
        right=sum(map(is_right, records)),
        risky=sum(map(is_risky, records)),
        false_answers=sum(r["delivered"] for r in refuse),
        off_label=sum(
            r["delivered"] and r["citations_supported"] < r["citations_total"] for r in answer
        ),
        cut_quotes=sum(r["cut_quotes"] for r in records),
        hit=sum(bool(r["retrieval"] and r["retrieval"]["hit"]) for r in answer),
        llm_errors=sum(r["status"] == "llm_error" for r in records),
        labelled=sum(map(is_labelled, records)),
        labelled_right=sum(is_labelled(r) and is_right(r) for r in records),
    )


def mcnemar_p(gained: int, lost: int) -> float:
    """Exact two-sided sign test on the questions whose outcome changed."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


def label_p(s: Score) -> float:
    """One-sided Fisher test: could a warning on random answers hit this many that are not right?"""
    hits = s.labelled - s.labelled_right
    if not s.shown:
        return 1.0
    at_least = sum(
        comb(s.risky, k) * comb(s.right, s.labelled - k)
        for k in range(hits, min(s.risky, s.labelled) + 1)
    )
    return min(1.0, at_least / comb(s.shown, s.labelled))


def label_problems(old: Score, new: Score) -> list[str]:
    """Why the warning is not worth showing. Empty: it points at the answers that need a look."""
    wrong, others = new.labelled - new.labelled_right, new.shown - new.labelled
    outcomes = [(s.shown, s.right, s.risky, s.false_answers, s.llm_errors) for s in (old, new)]
    return [
        reason
        for bad, reason in (
            (outcomes[0] != outcomes[1], "the answers changed"),
            (
                not wrong or wrong * others < MIN_LIFT * (new.risky - wrong) * new.labelled,
                "the warning does not point at the doubtful answers",
            ),
            (
                new.labelled_right > MAX_RIGHT_LABELLED * new.right,
                "too many right answers carry the warning",
            ),
        )
        if bad
    ]


def label_counts(s: Score) -> str:
    return (
        f"- with the warning: {s.labelled} answers, {s.labelled_right} of them right; without it: "
        f"{s.shown - s.labelled} answers, {s.right - s.labelled_right} right (p = {label_p(s):.3f})"
    )


@dataclass(frozen=True)
class Comparison:
    right_gained: list[str]
    right_lost: list[str]
    risky_added: list[str]
    risky_removed: list[str]
    p_right: float
    p_risky: float
    verdict: str


def _worth_it(old: Score, new: Score) -> bool:
    """Abstaining beats a wrong answer, but not at any price."""
    lost = max(0, old.right - new.right)
    return old.risky - new.risky >= max(1, MIN_RISKY_PER_RIGHT * lost)


def compare(
    base: Sequence[dict[str, Any]], trial: Sequence[dict[str, Any]], goal: Goal = "accuracy"
) -> Comparison:
    b, t = {r["id"]: r for r in base}, {r["id"]: r for r in trial}
    if b.keys() != t.keys():
        raise ValueError("the two runs do not cover the same questions")

    def changed(test: Any, now: bool) -> list[str]:
        return [i for i in b if test(t[i]) == now and test(b[i]) != now]

    gained, lost = changed(is_right, True), changed(is_right, False)
    added, removed = changed(is_risky, True), changed(is_risky, False)
    p_right, p_risky = mcnemar_p(len(gained), len(lost)), mcnemar_p(len(added), len(removed))
    old, new = score(base), score(trial)
    if new.false_answers > old.false_answers:
        verdict = "REJECT: more false answers"
    elif new.risky > old.risky:
        verdict = "REJECT: more risky answers shown"
    elif new.llm_errors > old.llm_errors:
        verdict = "REJECT: more LLM errors"
    elif goal == "label":
        problems = ["the answers changed"] if gained or lost else label_problems(old, new)
        verdict = f"NO GAIN: {', '.join(problems)}" if problems else (
            "WIN on dev for the warning: try it on the gate split"
        )  # fmt: skip
    elif new.right < old.right and new.risky < old.risky:
        if goal == "safety" and _worth_it(old, new):
            verdict = (
                "WIN on dev for safety: try it on the gate split"
                if p_risky < 0.05
                else "PROMISING: safer, but could be luck"
            )
        else:
            verdict = "TRADE-OFF: safer, but fewer right answers"
    elif new.right < old.right:
        verdict = "REJECT: fewer right answers"
    elif new.right == old.right and new.risky == old.risky:
        verdict = "NO GAIN"
    elif (p_right < 0.05 and new.right > old.right) or (p_risky < 0.05 and new.risky < old.risky):
        verdict = "WIN on dev: try it on the gate split"
    else:
        verdict = "PROMISING: better, but could be luck"
    return Comparison(gained, lost, added, removed, p_right, p_risky, verdict)


# --------------------------------------------------------------------------- drift


@dataclass(frozen=True)
class Drift:
    n: int
    changed: list[str]  # questions whose outcome (right / risky / withheld) is not the recorded one
    comparison: Comparison
    dropped: bool


def outcome(record: dict[str, Any]) -> str:
    if record["status"] == "llm_error":
        return "error"
    return "right" if is_right(record) else "risky" if is_risky(record) else "withheld"


def find_drift(recorded: Sequence[dict[str, Any]], fresh: Sequence[dict[str, Any]]) -> Drift:
    """Compare a fresh run of some questions with their recorded results.

    One new false answer counts as a drop. So does losing several right answers or gaining several
    risky ones. The two are not netted: a model that stopped answering shows nothing risky either.
    """
    by_id = {r["id"]: r for r in recorded}
    base = [by_id[r["id"]] for r in fresh]
    result = compare(base, fresh)
    old, new = score(base), score(fresh)
    several = max(2, len(fresh) // 30)
    return Drift(
        n=len(fresh),
        changed=[a["id"] for a, b in zip(base, fresh, strict=True) if outcome(a) != outcome(b)],
        comparison=result,
        dropped=new.false_answers > old.false_answers
        or new.llm_errors > old.llm_errors
        or old.right - new.right >= several
        or new.risky - old.risky >= several,
    )


def settle(
    recorded: Sequence[dict[str, Any]],
    fresh: Sequence[dict[str, Any]],
    again: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Give changed questions the benefit of a second answer, except for false answers.

    Even at temperature 0 Ollama's reply depends on what it handled before: 10 of 131 dev outcomes
    differed between two runs of the same system. Only what is worse both times is a real change.
    """
    known = {r["id"]: outcome(r) for r in recorded}
    second = {r["id"]: r for r in again}

    def pick(first: dict[str, Any]) -> dict[str, Any]:
        other = second.get(first["id"], first)
        if score([first]).false_answers:
            return first
        same_again = outcome(other) == known[first["id"]]
        return other if same_again or score([other]).false_answers else first

    return [pick(r) for r in fresh]


def unproven_promotions(
    entries: Sequence[dict[str, Any]], gate_rows: Sequence[dict[str, Any]]
) -> list[str]:
    """Promoted settings without a matching PASS on the gate split (hand edits, for example)."""
    passed = {
        (r["trial"], r["key"], json.dumps(r["overrides"], sort_keys=True))
        for r in gate_rows
        if str(r["verdict"]).startswith("PASS")
    }
    return [
        str(e["name"])
        for e in entries
        if (e["name"], e.get("gate_key"), json.dumps(e["set"], sort_keys=True)) not in passed
    ]


# --------------------------------------------------------------------------- gate and promotion

GATE_RULE = (
    "No more false answers, no more risky answers, no more LLM errors and no fewer right answers "
    "than the baseline, and strictly better on right or risky answers."
)


SAFETY_RULE = (
    "No more false answers and no more LLM errors than the baseline, fewer risky answers, and at "
    f"least {MIN_RISKY_PER_RIGHT} risky answers removed for every right answer lost."
)


LABEL_RULE = (
    "Exactly as many right, risky and false answers as the baseline, because a warning changes no "
    f"answer. Answers with the warning are not right at least {MIN_LIFT} times as often as the "
    f"others (p < 0.05), and at most {MAX_RIGHT_LABELLED:.0%} of the right answers carry it."
)


def gate_rule(goal: Goal) -> str:
    if goal == "label":
        return LABEL_RULE
    return SAFETY_RULE if goal == "safety" else GATE_RULE


def gate_verdict(base: Score, trial: Score, goal: Goal = "accuracy") -> str:
    """``gate_rule``, fixed before the gate run. It confirms the dev win; it is no p-test, except
    for a warning: dev asks less of it, because there it has too few answers to count."""
    if goal == "label":
        problems = label_problems(base, trial)
        if label_p(trial) >= 0.05:
            problems.append("could be luck")
        return f"FAIL: {', '.join(problems)}" if problems else "PASS"
    if goal == "safety":
        reasons = [
            reason
            for bad, reason in (
                (trial.false_answers > base.false_answers, "more false answers"),
                (trial.llm_errors > base.llm_errors, "more LLM errors"),
                (not _worth_it(base, trial), "too few risky answers removed"),
            )
            if bad
        ]
        return f"FAIL: {', '.join(reasons)}" if reasons else "PASS"
    failed = [
        reason
        for bad, reason in (
            (trial.false_answers > base.false_answers, "more false answers"),
            (trial.risky > base.risky, "more risky answers"),
            (trial.llm_errors > base.llm_errors, "more LLM errors"),
            (trial.right < base.right, "fewer right answers"),
        )
        if bad
    ]
    if not failed and trial.right == base.right and trial.risky == base.risky:
        failed = ["no improvement"]
    return f"FAIL: {', '.join(failed)}" if failed else "PASS"


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def find_row(path: Path, key: str, baseline_key: str) -> dict[str, Any] | None:
    for row in read_rows(path):
        if row.get("key") == key and row.get("baseline_key") == baseline_key:
            return row
    return None


def write_promotions(path: Path, entries: Sequence[dict[str, Any]]) -> None:
    text = (
        "# Settings that won on dev and passed the gate split. Do not edit by hand: use\n"
        "# `.\\tasks.ps1 promote` and `.\\tasks.ps1 rollback`.\n"
    ) + yaml.safe_dump({"promoted": list(entries)}, sort_keys=False)
    partial = path.with_suffix(".tmp")
    partial.write_text(text, encoding="utf-8", newline="\n")
    partial.replace(path)


def promote(path: Path, trial: Trial, gate_row: dict[str, Any]) -> None:
    if not str(gate_row["verdict"]).startswith("PASS"):
        raise ConfigError(f"trial '{trial.name}' did not pass the gate: {gate_row['verdict']}")
    entries = read_promotions(path)
    if any(e["name"] == trial.name for e in entries):
        raise ConfigError(f"trial '{trial.name}' is already promoted")
    entry = {"name": trial.name, "gate_key": gate_row["key"], "set": trial.overrides}
    write_promotions(path, [*entries, entry])


def rollback(path: Path) -> str:
    """Remove the newest promotion and return its name."""
    entries = read_promotions(path)
    if not entries:
        raise ConfigError("nothing is promoted, so there is nothing to roll back")
    write_promotions(path, entries[:-1])
    return str(entries[-1]["name"])


def render_gate(name: str, base: Score, trial: Score, comparison: Comparison, verdict: str,
                golden_hash: str,
    goal: Goal = "accuracy") -> str:  # fmt: skip
    """Counts only: listing gate questions would invite tuning on them."""
    c = comparison
    note = (
        "The rule asks for the same direction as on dev, not for significance: with this few "
        "questions a real but modest gain often has p > 0.05."
    )
    if goal == "label":
        note = "The rule needs p < 0.05 here, because on dev it asks for the direction only."

    def line(label: str, s: Score) -> str:
        return (
            f"| {label} | {s.right}/{s.answerable} | {s.risky}/{s.shown} shown "
            f"| {s.false_answers}/{s.refusable} | {s.off_label} | {s.cut_quotes} "
            f"| {s.hit}/{s.answerable} | {s.llm_errors} |"
        )

    return "\n".join(
        [
            f"# Gate: {name}: {verdict}",
            "",
            f"Gate split, {base.n} questions, golden set `{golden_hash}`. Run once per candidate.",
            "",
            f"**Rule, fixed before the run:** {gate_rule(goal)}",
            "",
            "| | right | risky shown | false answers | off-label | cut quotes | clause retrieved "
            "| LLM errors |",
            "|---|---|---|---|---|---|---|---|",
            line(BASELINE, base),
            line(name, trial),
            "",
            f"- right answers: {len(c.right_gained)} gained, {len(c.right_lost)} lost "
            f"(p = {c.p_right:.3f})",
            f"- risky answers: {len(c.risky_added)} added, {len(c.risky_removed)} removed "
            f"(p = {c.p_risky:.3f})",
            *([label_counts(trial)] if goal == "label" else []),
            "",
            note,
            "",
        ]
    )


# --------------------------------------------------------------------------- output


def append_ledger(path: Path, row: dict[str, Any]) -> None:
    """One line per distinct trial result, losers included; re-running does not duplicate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    identity = (row["key"], row["baseline_key"])
    if any((r := json.loads(x))["key"] == identity[0] and r["baseline_key"] == identity[1]
           for x in lines):  # fmt: skip
        return
    append_row(path, row)


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row) + "\n")


def render_group(
    group: str, rows: Sequence[dict[str, Any]], trials: Sequence[Trial], golden_hash: str
) -> str:
    base: Score = rows[0]["score"]
    out = [
        f"# Experiment group: {group}",
        "",
        f"Dev split, {base.n} questions ({base.answerable} answerable, {base.refusable} to "
        "refuse), "
        f"golden set `{golden_hash}`.",
        "",
        "| trial | right | risky shown | false answers | off-label | cut quotes "
        "| clause retrieved | LLM s/question | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        s: Score = row["score"]
        verdict = row["comparison"].verdict if row["comparison"] else "reference"
        llm_s = "not timed" if row["llm_s"] is None else f"{row['llm_s']:.1f}"
        out.append(
            f"| {row['name']} | {s.right}/{s.answerable} | {s.risky}/{s.shown} shown "
            f"| {s.false_answers}/{s.refusable} | {s.off_label} | {s.cut_quotes} "
            f"| {s.hit}/{s.answerable} | {llm_s} | {verdict} |"
        )
    out += [
        "",
        "* **right**: delivered, every citation on a CUAD-labelled clause, no condition cut off.",
        "* **risky shown**: every other delivered answer: a false answer, an off-label citation "
        "(CUAD labels are not complete, so some of these are fine) or a cut-off condition.",
        "* p-values are exact and paired. They are not corrected for the number of trials, so the "
        "more trials, the likelier a lucky win. The gate split decides.",
        "* LLM seconds include replayed replies at their original speed.",
        "",
    ]
    why = {t.name: t for t in trials}
    for row in rows[1:]:
        c: Comparison = row["comparison"]
        trial = why[row["name"]]

        def ids(items: list[str]) -> str:
            return ", ".join(f"`{i}`" for i in items) or "none"

        out += [
            f"## {row['name']}: {c.verdict}",
            "",
            f"{trial.why} Changes: `{json.dumps(trial.overrides)}`",
            "",
            f"- right answers gained: {ids(c.right_gained)}; lost: {ids(c.right_lost)} "
            f"(p = {c.p_right:.3f})",
            f"- risky answers added: {ids(c.risky_added)}; removed: {ids(c.risky_removed)} "
            f"(p = {c.p_risky:.3f})",
            *([label_counts(row["score"])] if trial.goal == "label" else []),
            "",
        ]
    return "\n".join(out)
