"""Train the two clause-checker models on Kaggle (GPU T4 x2). See training/README.md.

    !python /kaggle/input/<your dataset>/train_checker.py

Needs only torch, transformers and huggingface_hub, which Kaggle has. With two GPUs both models
train at the same time. Everything to download ends up in one file: checker_models.zip.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SETUP: dict[str, dict[str, Any]] = {
    # Scores whole chunks: which ones reach the writer? Small: it reads 20 chunks a question.
    "rerank": {"base": "cross-encoder/ms-marco-MiniLM-L6-v2", "max_len": 512, "batch": 48,
               "lr": 3e-5, "epochs": 4, "best": "mrr", "area": 32 * 512**2},
    # Judges one statement: does it answer the question? Larger, because it reads only a few.
    "judge": {"base": "cross-encoder/nli-deberta-v3-base", "max_len": 352, "batch": 32,
              "lr": 2e-5, "epochs": 3, "best": "average_precision", "area": 16 * 352**2},
}  # fmt: skip
# "area" is the largest texts x length^2 that is sent through the GPU at once (16 GB); a batch above
# it is split and its gradients are added up, which gives the same step.
OVERFLOW = 3  # exit code: half precision does not work here
# Nobody labelled these, and a search for the topic's words finds something: maybe they are right.
UNSURE_WEIGHT = 0.2
IDENTITY = "torch.nn.modules.linear.Identity"  # the saved model returns the raw score
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.txt", "spm.model",
)  # fmt: skip


def say(*parts: object) -> None:
    print(*parts, flush=True)


# ------------------------------------------------------------------------------------- data


def find_data(folder: str | None) -> Path:
    here = Path(__file__).resolve().parent
    roots = [Path(folder)] if folder else [here, Path("/kaggle/input")]
    for root in roots:
        found = sorted(root.rglob("meta.json")) if root.exists() else []
        for meta in found:
            if any(meta.parent.glob("judge-train.jsonl*")):
                return meta.parent
    raise SystemExit(f"error: no training data in {[str(r) for r in roots]}; add the dataset")


def read_rows(folder: Path, name: str, expected: int) -> list[dict[str, Any]]:
    """Reads the file whether or not Kaggle has unpacked it."""
    path = next((p for p in sorted(folder.glob(f"{name}.jsonl*")) if p.is_file()), None)
    if path is None:  # unpacked into a folder of its own
        path = next(p for p in sorted(folder.rglob(f"{name}.jsonl*")) if p.is_file())
    with path.open("rb") as handle:
        packed = handle.read(2) == b"\x1f\x8b"
    opener: Any = gzip.open if packed else open
    with opener(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    if len(rows) != expected:
        raise SystemExit(f"error: {path} has {len(rows)} rows, expected {expected}: upload again")
    return rows


# ------------------------------------------------------------------------------------- scores


def average_precision(scored: list[tuple[float, int]]) -> float:
    """Area under the precision-recall curve. Equal scores count in the worst order."""
    hits, total = 0, 0.0
    for rank, (_, y) in enumerate(sorted(scored, key=lambda s: (-s[0], s[1])), 1):
        if y:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def ranking_scores(rows: list[dict[str, Any]], scores: list[float]) -> dict[str, float]:
    groups: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for row, value in zip(rows, scores, strict=True):
        groups[row["group"]].append((value, row["y"]))
    ranks = []
    for group in groups.values():
        order = sorted(group, key=lambda s: (-s[0], s[1]))
        ranks.append(next(i for i, (_, y) in enumerate(order, 1) if y))
    n = len(ranks)
    if not n:
        return {"questions": 0}
    return {
        "questions": n,
        "mrr": round(sum(1 / r for r in ranks) / n, 4),
        **{f"found_in_top{k}": round(sum(r <= k for r in ranks) / n, 4) for k in (1, 3, 5, 8)},
    }


def judge_scores(rows: list[dict[str, Any]], scores: list[float]) -> dict[str, Any]:
    sure = [
        (s, r["y"], r["kind"]) for r, s in zip(rows, scores, strict=True) if r["kind"] != "unsure"
    ]
    right = sum(y for _, y, _ in sure)
    if not right:
        return {"rows": len(sure)}
    table = []
    for wanted in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98):
        limit = math.log(wanted / (1 - wanted))
        shown = [(y, kind) for s, y, kind in sure if s >= limit]
        good = sum(y for y, _ in shown)
        table.append(
            {
                "probability": wanted,
                "right_kept": round(good / right, 3),
                "wrong_accepted": round((len(shown) - good) / max(1, len(sure) - right), 4),
                "precision": round(good / len(shown), 3) if shown else None,
            }
        )
    kinds: dict[str, list[bool]] = defaultdict(list)
    for s, y, kind in sure:
        if not y:
            kinds[kind].append(s >= 0)
    return {
        "rows": len(sure),
        "average_precision": round(average_precision([(s, y) for s, y, _ in sure]), 4),
        "thresholds": table,
        "wrong_accepted_at_0.5": {k: round(sum(v) / len(v), 4) for k, v in sorted(kinds.items())},
    }


# ------------------------------------------------------------------------------------- training


def train(task: str, args: argparse.Namespace) -> None:
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    transformers.utils.logging.disable_progress_bar()

    setup = SETUP[task]
    base = getattr(args, f"{task}_base") or setup["base"]
    folder = find_data(args.data)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    unseen = set(meta["unseen_topics"])
    rows = {
        part: read_rows(folder, f"{task}-{part}", meta["files"][f"{task}-{part}.jsonl.gz"]["rows"])
        for part in ("train", "check")
    }
    epochs, batch_size = args.epochs or setup["epochs"], args.batch or setup["batch"]
    if args.smoke:
        rows["train"] = rows["train"][:96]
        keep = {r.get("group") for r in rows["check"][:200]} if task == "rerank" else set()
        rows["check"] = [r for r in rows["check"] if r.get("group") in keep][:200] or rows["check"][
            :120
        ]
        epochs, batch_size = 1, 8

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # On Kaggle this downloads the base model; at home the copy on disk is used.
    source = Path(base) if Path(base).is_dir() else Path(
        snapshot_download(
            base, allow_patterns=["config.json", "model.safetensors", *TOKENIZER_FILES],
            local_files_only=args.offline,
        )
    )  # fmt: skip
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=1, ignore_mismatched_sizes=True
    )
    model = model.float().to(device)  # weights stored in half precision would not train
    out = Path(args.out) / task
    out.mkdir(parents=True, exist_ok=True)

    def encode(part: str) -> list[dict[str, Any]]:
        encoded = []
        items = rows[part]
        for i in range(0, len(items), 1000):
            some = items[i : i + 1000]
            # Only the passage is cut, never the question.
            tokens = tokenizer(
                [r["q"] for r in some], [r["p"] for r in some],
                truncation="only_second", max_length=setup["max_len"],
            )  # fmt: skip
            encoded += [{k: tokens[k][j] for k in tokens} for j in range(len(some))]
        return encoded

    started = time.time()
    data = {part: encode(part) for part in rows}
    say(f"{len(rows['train'])} training rows, {len(rows['check'])} check rows, {base}, {device}")

    def collate(part: str, chosen: list[int]) -> dict[str, Any]:
        batch = tokenizer.pad([data[part][i] for i in chosen], return_tensors="pt")
        return {k: v.to(device) for k, v in batch.items()}

    amp = device == "cuda" and not args.fp32
    scaler = torch.amp.GradScaler(device, enabled=amp)

    def predict(part: str) -> list[float]:
        model.eval()
        order = sorted(range(len(data[part])), key=lambda i: len(data[part][i]["input_ids"]))
        scores = [0.0] * len(order)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=amp):
            for i in range(0, len(order), batch_size * 2):
                chosen = order[i : i + batch_size * 2]
                values = model(**collate(part, chosen)).logits.float().view(-1).tolist()
                for index, value in zip(chosen, values, strict=True):
                    scores[index] = value
        model.train()
        return scores

    def measure() -> tuple[dict[str, Any], list[float]]:
        scores = predict("check")
        if not all(math.isfinite(s) for s in scores):
            say("some scores are not numbers")
            raise SystemExit(OVERFLOW)
        score = ranking_scores if task == "rerank" else judge_scores
        report = {}
        for name, wanted in (("known topics", False), ("topics never trained", True)):
            pairs = [
                (r, s)
                for r, s in zip(rows["check"], scores, strict=True)
                if (r["topic"] in unseen) is wanted
            ]
            report[name] = score([r for r, _ in pairs], [s for _, s in pairs])
        return report, scores

    history: list[dict[str, Any]] = []
    if task == "rerank":  # the judge starts with a new, untrained last layer: nothing to compare
        before, _ = measure()
        history.append({"epoch": 0, **before})
        say("before training:", json.dumps(before))

    def batches() -> list[list[int]]:
        """Random batches of texts of similar length, so that little is spent on padding."""
        order = list(range(len(data["train"])))
        random.shuffle(order)
        size, result = batch_size * 50, []
        for i in range(0, len(order), size):
            block = sorted(order[i : i + size], key=lambda j: len(data["train"][j]["input_ids"]))
            result += [block[j : j + batch_size] for j in range(0, len(block), batch_size)]
        random.shuffle(result)
        return result

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}],
        lr=setup["lr"],
    )
    loss_of = torch.nn.BCEWithLogitsLoss(reduction="none")
    area = setup["area"] // ((8 if args.smoke else 1) * (1 if amp else 2))

    def pieces(chosen: list[int]) -> list[list[int]]:
        longest = max(len(data["train"][i]["input_ids"]) for i in chosen)
        n = max(1, area // longest**2)
        return [chosen[i : i + n] for i in range(0, len(chosen), n)]

    per_epoch = math.ceil(len(data["train"]) / batch_size)
    total = per_epoch * epochs
    step, skipped, best, loss_sum, loss_n = 0, 0, -1.0, 0.0, 0
    clock, timed_from = time.time(), 0
    model.train()
    for epoch in range(1, epochs + 1):
        for chosen in batches():
            if step >= total:
                break
            progress = step / total
            factor = min(1.0, progress / 0.06) if progress < 0.06 else (1 - progress) / 0.94
            for group in optimizer.param_groups:
                group["lr"] = setup["lr"] * max(factor, 0.01)
            weight_of = [
                UNSURE_WEIGHT if rows["train"][i]["kind"] == "unsure" else 1.0 for i in chosen
            ]
            whole, value_sum = sum(weight_of), 0.0
            step += 1
            for piece in pieces(chosen):
                some = [rows["train"][i] for i in piece]
                y = torch.tensor([float(r["y"]) for r in some], device=device)
                weight = torch.tensor(
                    [UNSURE_WEIGHT if r["kind"] == "unsure" else 1.0 for r in some], device=device
                )
                with torch.autocast(device, dtype=torch.float16, enabled=amp):
                    logits = model(**collate("train", piece)).logits
                loss = (loss_of(logits.float().view(-1), y) * weight).sum() / whole
                value_sum += float(loss.detach())
                if not math.isfinite(value_sum):
                    break
                scaler.scale(loss).backward()
            if not math.isfinite(value_sum):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped > 20:
                    raise SystemExit(OVERFLOW)
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            loss_sum, loss_n = loss_sum + value_sum, loss_n + 1
            if step == 20:
                clock, timed_from = time.time(), step
            if step % 200 == 0 or step == 100:
                each = (time.time() - clock) / (step - timed_from)
                allowed = int((args.minutes * 60 - (time.time() - started)) / each) + step
                if allowed < total:
                    say(f"shortened from {total} to {allowed} steps to stay in {args.minutes} min")
                    total = max(allowed, step + 1)
                say(
                    f"epoch {epoch} step {step}/{total} loss {loss_sum / loss_n:.4f} "
                    f"about {each * (total - step) / 60:.0f} min left"
                )
                loss_sum, loss_n = 0.0, 0
        after, scores = measure()
        history.append({"epoch": epoch, **after})
        value = after["known topics"].get(setup["best"], 0.0)
        say(f"after epoch {epoch}: {setup['best']} {value}", json.dumps(after))
        if value > best:
            best = value
            model.config.sentence_transformers = {"activation_fn": IDENTITY}
            model.config.sbert_ce_default_activation_function = IDENTITY
            model.save_pretrained(out)
            for name in TOKENIZER_FILES:  # unchanged, so that every library version can read them
                if (source / name).exists():
                    shutil.copyfile(source / name, out / name)
            example = [
                {
                    "q": rows["check"][i]["q"],
                    "p": rows["check"][i]["p"],
                    "score": round(scores[i], 4),
                }
                for i in range(0, len(scores), max(1, len(scores) // 20))
            ]
            report = {
                "task": task, "base": base, "best_epoch": epoch, "history": history,
                "max_len": setup["max_len"], "batch": batch_size, "lr": setup["lr"],
                "seed": args.seed, "smoke": args.smoke, "skipped_batches": skipped,
                "data": {k: v["sha256"] for k, v in meta["files"].items() if k.startswith(task)},
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "minutes": round((time.time() - started) / 60, 1),
                "example_scores": example,  # the laptop must get the same scores
            }  # fmt: skip
        if step >= total:
            break
    report["history"] = history
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    say(f"saved {out} (epoch {report['best_epoch']}, {setup['best']} {best})")


# ------------------------------------------------------------------------------------- both


def run_all(args: argparse.Namespace, tasks: list[str]) -> int:
    """One process per model; at the same time if every model has its own GPU."""
    gpus = 0
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        gpus = sum(line.startswith("GPU") for line in listed.stdout.splitlines())
    except FileNotFoundError:
        pass
    if not gpus and not args.smoke:
        say("error: no GPU. In the notebook: Settings > Accelerator > GPU T4 x2")
        return 2
    say(f"{gpus} GPU(s); training {' and '.join(tasks)}")
    extra = sys.argv[1:]
    failed: list[str] = []

    def run(task: str, gpu: int, more: list[str]) -> int:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        script = str(Path(__file__).resolve())
        process = subprocess.Popen(
            [sys.executable, script, *extra, "--task", task, "--worker", *more],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace",
        )  # fmt: skip
        assert process.stdout is not None
        for line in process.stdout:
            if line.strip():
                say(f"[{task}] {line.rstrip()}")
        return process.wait()

    def start(task: str, gpu: int) -> None:
        code = run(task, gpu, [])
        if code == OVERFLOW and not args.fp32:
            say(f"[{task}] half precision overflows here: starting again in full precision")
            code = run(task, gpu, ["--fp32"])
        if code != 0:
            failed.append(task)

    threads = [threading.Thread(target=start, args=(t, i)) for i, t in enumerate(tasks)]
    for thread in threads:
        thread.start()
        if gpus < len(tasks):
            thread.join()
    for thread in threads:
        thread.join()
    done = [t for t in tasks if t not in failed]
    package = Path(args.out) / "checker_models.zip"
    if done:
        with zipfile.ZipFile(package, "w", zipfile.ZIP_STORED) as archive:
            for task in done:
                for file in sorted((Path(args.out) / task).iterdir()):
                    archive.write(file, f"{task}/{file.name}")
        say(f"download this file: {package} ({package.stat().st_size / 1e6:.0f} MB)")
    for task in failed:
        say(f"error: {task} failed; its last lines above say why. Rerun it with --task {task}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="train the clause checker")
    parser.add_argument("--task", choices=["all", *SETUP], default="all")
    parser.add_argument("--data", help="folder with meta.json (default: found by itself)")
    kaggle = Path("/kaggle/working")
    parser.add_argument("--out", default=str(kaggle if kaggle.exists() else Path("checker_out")))
    parser.add_argument("--minutes", type=float, default=150, help="time limit for each model")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, help="smaller if the GPU runs out of memory")
    parser.add_argument("--rerank-base")
    parser.add_argument("--judge-base")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--fp32", action="store_true", help="full precision: slower, never overflows"
    )
    parser.add_argument("--smoke", action="store_true", help="a few rows only, also without a GPU")
    parser.add_argument("--offline", action="store_true", help="only base models already on disk")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        train(args.task, args)
        return 0
    return run_all(args, list(SETUP) if args.task == "all" else [args.task])


if __name__ == "__main__":
    sys.exit(main())
