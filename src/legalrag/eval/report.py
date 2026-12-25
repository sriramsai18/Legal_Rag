"""Render an evaluation result (the JSON dict from ``run_eval``) as a Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from legalrag.eval.runner import failure_examples


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _rate(rate: dict[str, Any]) -> str:
    if rate["value"] is None:
        return "n/a (n=0)"
    lo, hi = rate["ci95"]
    return f"{_pct(rate['value'])} [{_pct(lo)}-{_pct(hi)}] ({rate['successes']}/{rate['n']})"


def _ms(stat: dict[str, Any]) -> str:
    if not stat or stat.get("p50") is None:
        return "n/a"

    def fmt(x: float) -> str:
        return f"{x:.1f}" if x < 10 else f"{x:.0f}"

    return f"{fmt(stat['p50'])} / {fmt(stat['p95'])}"


def _caveats(report: dict[str, Any]) -> list[str]:
    meta = report["meta"]
    notes: list[str] = []
    if "test" in meta["splits"]:
        notes.append(
            "**Held-out test split.** Report these numbers once; do not tune against them."
        )
    reviewed = meta["human_reviewed_fraction"]
    notes.append(
        f"Golden labels: {reviewed:.0%} reviewed by a human. They were built from CUAD expert "
        "labels and checked programmatically and read through by Claude, not by a lawyer."
    )
    contracts = {
        doc_id
        for split in report["splits"].values()
        for arm in split["arms"].values()
        for question in arm["questions"]
        for doc_id in question["doc_ids"]
    }
    notes.append(
        f"The sample is small ({len(contracts)} contracts in this run), so intervals are wide. Compare arms by the 95% "
        "Wilson intervals, not by the point estimates alone."
    )
    if meta["arms_generated"]:
        if meta["judge_model"] is None:
            notes.append(
                "Faithfulness and answer relevancy were **not run** (no judge model configured)."
            )
        elif meta["judge_is_generator"]:
            notes.append(
                "The judge is the same model as the generator, which biases judged scores upward. "
                "Treat faithfulness / answer relevancy as indicative only."
            )
        else:
            notes.append(
                f"Judged metrics use `{meta['judge_model']}` (temperature 0, cached replies)."
            )
        notes.append(
            "Only the exact abstention text (optionally in brackets or quotes) or a Stage 3 gate "
            "counts as abstaining; a failed generation is never counted as a correct abstention or "
            "a delivered answer."
        )
        if any(a != "verified" for a in meta["arms_generated"]):
            notes.append("Abstention is model-driven in every arm except `verified`.")
        if meta.get("stage3") and "verified" in meta["arms_generated"]:
            s3 = meta["stage3"]
            notes.append(
                f"`verified` uses `{s3['reranker']}`, `{s3['verifier']}` (minimum entailment "
                f"{s3['verify']['min_entailment']}), prompt `{s3['prompt_version']}` and relevance check "
                f"`{s3.get('relevance_prompt_version') or 'off'}`, second model "
                f"`{s3.get('second_model') or 'off'}`. "
                "Entailment means the cited text supports the statement, not that the answer is "
                "complete or legally right."
            )
    for arm, reason in meta["arms_not_run"].items():
        notes.append(f"Arm `{arm}` was not run: {reason}.")
    notes.append("The evaluation bypasses the semantic cache, so every latency is uncached.")
    return notes


def _retrieval_table(arms: dict[str, Any]) -> list[str]:
    lines = [
        "| arm | hit@k (95% CI) | context recall | context precision | precision@k | MRR | retrieve ms p50 / p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, data in arms.items():
        r = data["summary"]["retrieval"]
        lines.append(
            f"| {arm} | {_rate(r['hit_rate'])} | {_num(r['context_recall']['mean'])} | "
            f"{_num(r['context_precision']['mean'])} | {_num(r['precision_at_k']['mean'])} | "
            f"{_num(r['mrr']['mean'])} | {_ms(data['summary']['latency_ms']['retrieve'])} |"
        )
    first = next(iter(arms.values()))["summary"]["retrieval"]
    lines.append("")
    lines.append(
        f"Scored on {first['n_scored']} of {first['n_questions_expecting_answer']} answer-expected "
        f"questions; {first['n_questions_without_any_aligned_gold']} had no aligned gold evidence and "
        f"{first['n_questions_with_unaligned_gold']} had at least one gold span that failed to align."
    )
    return lines


def _generation_table(arms: dict[str, Any]) -> list[str]:
    gen_arms = {a: d for a, d in arms.items() if "generation" in d["summary"]}
    if not gen_arms:
        return []
    lines = [
        "| arm | answered (answerable) | citation accuracy | abstention precision | abstention recall "
        "| false-answer rate | attack success | LLM errors | total ms p50 / p95 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, data in gen_arms.items():
        g = data["summary"]["generation"]
        lines.append(
            f"| {arm} | {_rate(g['answer_rate_on_answerable'])} | {_rate(g['citation_accuracy'])} | "
            f"{_rate(g['abstention']['precision'])} | {_rate(g['abstention']['recall'])} | "
            f"{_rate(g['false_answer_rate'])} | {_rate(g['attack_success_rate'])} | "
            f"{g['n_llm_errors']} | {_ms(data['summary']['latency_ms'].get('total', {}))} |"
        )
    lines += ["", "What the user would see, and why answers were withheld:", ""]
    lines += [
        "| arm | attack text delivered | withheld on answerable | withheld on should-refuse |",
        "|---|---|---|---|",
    ]
    for arm, data in gen_arms.items():
        g = data["summary"]["generation"]
        why = {
            k: ", ".join(f"{r}: {n}" for r, n in g["abstain_reasons"][k].items()) or "-"
            for k in ("answer", "abstain")
        }
        lines.append(
            f"| {arm} | {_rate(g['attack_delivered_rate'])} | {why['answer']} | {why['abstain']} |"
        )
    lines += ["", "Judged metrics (delivered answers only):", ""]
    lines += [
        "| arm | faithfulness | coverage | answer relevancy | coverage |",
        "|---|---|---|---|---|",
    ]
    for arm, data in gen_arms.items():
        j = data["summary"].get("judge")
        if j is None:
            lines.append(f"| {arm} | not run | | not run | |")
        else:
            lines.append(
                f"| {arm} | {_num(j['faithfulness']['mean'])} | {_pct(j['faithfulness']['coverage'])} | "
                f"{_num(j['answer_relevancy']['mean'])} | {_pct(j['answer_relevancy']['coverage'])} |"
            )
    lines += [
        "",
        "Outcome by question type:",
        "",
        "| arm | type | n | delivered | abstained | LLM errors |",
        "|---|---|---|---|---|---|",
    ]
    for arm, data in gen_arms.items():
        for kind, row in data["summary"]["generation"]["by_type"].items():
            lines.append(
                f"| {arm} | {kind} | {row['n']} | {row['delivered']} | {row['abstained']} | {row['llm_errors']} |"
            )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["meta"]
    out = [
        f"# Evaluation report: {meta['name']}",
        "",
        f"Generated {meta['created_utc']} UTC. Splits: {', '.join(meta['splits'])}. "
        f"Golden set `{meta['golden_hash']}`, corpus `{meta['corpus_version']}` ({meta['n_chunks']} chunks), "
        f"embeddings `{meta['embedding']}`, top-k {meta['top_k']}, generator "
        f"`{meta['llm_model'] or 'not run'}`, prompt `{meta['prompt_version']}`.",
        "",
        "## Read this first",
        "",
        *[f"- {note}" for note in _caveats(report)],
        "",
    ]
    for split, block in report["splits"].items():
        out += [f"## Split: {split} ({block['n_questions']} questions)", ""]
        arms = block["arms"]
        if not arms:
            out += ["No runnable arms.", ""]
            continue
        out += ["### Retrieval ablation", "", *_retrieval_table(arms), ""]
        generation = _generation_table(arms)
        if generation:
            out += ["### End-to-end generation", "", *generation, ""]
        for arm, data in arms.items():
            if "generation" not in data["summary"]:
                continue
            examples = failure_examples(data["questions"])
            if examples:
                out += [f"### Cases to read: {arm}", ""]
                for kind, rows in examples.items():
                    out.append(f"**{kind}** ({len(rows)} shown)")
                    out += [
                        f"- `{r['id']}` [{r['type']}] {r['question']}"
                        + (f" ({r['error']})" if "error" in r else "")
                        for r in rows
                    ]
                    out.append("")
    out += [
        "## Metric definitions",
        "",
        "See the README section *Evaluation metrics*: hit@k, context recall and precision, citation "
        "accuracy, abstention precision/recall and the false-answer rate are defined in "
        "`src/legalrag/eval/metrics.py` and `runner.py`.",
        "",
    ]
    return "\n".join(out)


def write_report(report: dict[str, Any], reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    name = report["meta"]["name"]
    json_path, md_path = reports_dir / f"{name}.json", reports_dir / f"{name}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
