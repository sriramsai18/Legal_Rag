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
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from legalrag.config import Settings, merge_settings, read_promotions
from legalrag.errors import ConfigError
from legalrag.eval.golden import GoldenSet, Split
from legalrag.generation.llm_client import ChatClient, LLMResult, StructuredClient
from legalrag.generation.prompts import PROMPT_VERSION
from legalrag.generation.structured import ANSWER_PROMPTS
from legalrag.generation.verified import CHECKS_VERSION
from legalrag.retrieval.rewrite import REWRITE_PROMPT_VERSION
from legalrag.verify.relevance import RELEVANCE_PROMPTS

TUNABLE = ("ingest", "retrieval", "rerank", "verifier", "answer")
BASELINE = "baseline"
Goal = Literal["accuracy", "safety"]
MIN_RISKY_PER_RIGHT = 2  # a safety trial must remove at least this many risky answers per right one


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
    if not settings.verifier.second_model:  # off: keep the keys of runs made before it existed
        del sections["verifier"]["second_model"]
    if not settings.rerank.blend:
        del sections["rerank"]["blend"]
    return _digest(
        {
            "settings": sections,
            "embedding": settings.embedding.model_dump(mode="json"),
            "llm": settings.llm.model_dump(mode="json"),
            "prompts": [
                ANSWER_PROMPTS[settings.answer.prompt],
                RELEVANCE_PROMPTS[settings.verifier.relevance_prompt],
                PROMPT_VERSION,
                REWRITE_PROMPT_VERSION,
                CHECKS_VERSION,
            ],
            "golden": golden_hash,
            "corpus": corpus_version,
            "limit": limit,
            **({} if split == "dev" else {"split": split}),
        }
    )


def split_only(golden: GoldenSet, split: Split, limit: int | None) -> GoldenSet:
    """One split's questions, never the sealed test split; ``limit`` is spread over all types."""
    if split == "test":
        raise ConfigError("experiments may not use the test split")
    questions = golden.for_split(split)
    if limit and limit < len(questions):
        questions = [questions[i * len(questions) // limit] for i in range(limit)]
    return golden.model_copy(update={"questions": questions})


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
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._stored[row["key"]] = row["result"]
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut off when a run was stopped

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
    )


def mcnemar_p(gained: int, lost: int) -> float:
    """Exact two-sided sign test on the questions whose outcome changed."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(gained, lost) + 1))
    return min(1.0, 2.0 * tail / float(2**n))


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


# --------------------------------------------------------------------------- gate and promotion

GATE_RULE = (
    "No more false answers, no more risky answers, no more LLM errors and no fewer right answers "
    "than the baseline, and strictly better on right or risky answers."
)


SAFETY_RULE = (
    "No more false answers and no more LLM errors than the baseline, fewer risky answers, and at "
    f"least {MIN_RISKY_PER_RIGHT} risky answers removed for every right answer lost."
)


def gate_rule(goal: Goal) -> str:
    return SAFETY_RULE if goal == "safety" else GATE_RULE


def gate_verdict(base: Score, trial: Score, goal: Goal = "accuracy") -> str:
    """``gate_rule``, fixed before the gate run. It confirms the dev win; it is no p-test."""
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
            "",
            "The rule asks for the same direction as on dev, not for significance: with this few "
            "questions a real but modest gain often has p > 0.05.",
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
            "",
        ]
    return "\n".join(out)
