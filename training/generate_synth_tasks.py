#!/usr/bin/env python3
"""
Generate a diverse, deterministic Seffle-REPL training task suite (zero overlap with `tasks_eval.json`).

Tasks specifically exercise Seffle's highest-leverage patterns:
- Multi-file bug discovery + batched `apply_patch` / `edit` + verification
- In-RAM Python log/CSV/JSON filtering instead of dumping raw files into context
- Multi-file `grep` + `glob` refactors
- Code-review diff inspection (both buggy PRs and clean controls)

Usage:
    python3 training/generate_synth_tasks.py --out training/runs/tasks_train.json --count 40
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
from dataclasses import dataclass
from pathlib import Path


def make_log_task(idx: int, rng: random.Random) -> dict:
    services = [f"svc_{c}" for c in ["alpha", "beta", "gamma", "delta", "omega"]]
    lines = []
    warn_counts = {s: 0 for s in services}
    err_latencies = []
    for _ in range(rng.randint(35, 65)):
        svc = rng.choice(services)
        lvl = rng.choices(["INFO", "WARN", "ERROR"], weights=[60, 20, 20])[0]
        ms = rng.randint(10, 2000)
        if lvl == "WARN":
            warn_counts[svc] += 1
        elif lvl == "ERROR":
            err_latencies.append(ms)
        lines.append(f"{lvl} service={svc} latency_ms={ms}")
    if not err_latencies:
        lines.append("ERROR service=svc_alpha latency_ms=500")
        err_latencies.append(500)
    err_latencies.sort()
    median = err_latencies[len(err_latencies) // 2]
    top_warn = sorted(warn_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    expected = {
        "total_lines": len(lines),
        "error_count": len(err_latencies),
        "median_error_ms": median,
        "top_warn_service": top_warn,
    }
    return {
        "id": f"train_log_{idx:03d}",
        "prompt": (
            "Parse `app.log` (format: `LEVEL service=<name> latency_ms=<int>`) and write `summary.json` "
            "with keys `total_lines`, `error_count`, `median_error_ms` (upper median: sorted_errors[len//2]), "
            "and `top_warn_service` (service with most WARN lines, tie-break alphabetically)."
        ),
        "setup_files": {"app.log": "\n".join(lines) + "\n"},
        "verify_cmd": f"python3 -c \"import json; d=json.load(open('summary.json')); assert d=={expected!r}, d\"",
    }


def make_bugfix_task(idx: int, rng: random.Random) -> dict:
    mult = rng.randint(2, 7)
    offset = rng.randint(1, 9)
    cap = rng.randint(50, 150)
    return {
        "id": f"train_bugfix_{idx:03d}",
        "prompt": "Fix the bugs in `core.py` and `fmt.py` so `python3 test_mod.py` passes.",
        "setup_files": {
            "core.py": (
                f"def score(xs):\n"
                f"    # Bug: wrong offset sign and missing cap\n"
                f"    return [x * {mult} - {offset} for x in xs]\n\n"
                f"def running_max(xs):\n"
                f"    if not xs:\n"
                f"        return []\n"
                f"    out = []\n"
                f"    cur = 0\n"
                f"    for x in xs:\n"
                f"        if x > cur:\n"
                f"            cur = x\n"
                f"        out.append(cur)\n"
                f"    return out\n"
            ),
            "fmt.py": (
                "def csv_row(vals):\n"
                "    # Bug: joins with ';' instead of ','\n"
                "    return ';'.join(str(v) for v in vals)\n"
            ),
            "test_mod.py": (
                f"from core import score, running_max\n"
                f"from fmt import csv_row\n"
                f"assert score([1, 5, 100]) == [min({cap}, x * {mult} + {offset}) for x in [1, 5, 100]], score([1, 5, 100])\n"
                f"assert running_max([-5, -2, -10, 0]) == [-5, -2, -2, 0], running_max([-5, -2, -10, 0])\n"
                f"assert csv_row([1, 2, 3]) == '1,2,3'\n"
                f"print('OK')\n"
            ),
        },
        "verify_cmd": "python3 test_mod.py",
    }


def make_refactor_task(idx: int, rng: random.Random) -> dict:
    old_fn = f"calc_v{idx}"
    new_fn = f"compute_v{idx}"
    n_files = rng.randint(3, 5)
    setup = {
        "lib.py": f"def {old_fn}(a, b):\n    return a * 2 + b\n",
    }
    test_lines = [f"from lib import {new_fn}"]
    for i in range(n_files):
        fname = f"mod_{i}.py"
        setup[fname] = f"from lib import {old_fn}\n\ndef run_{i}(x):\n    return {old_fn}(x, {i})\n"
        test_lines.append(f"from mod_{i} import run_{i}\nassert run_{i}(3) == {3 * 2 + i}")
    test_lines.append(f"assert not hasattr(__import__('lib'), '{old_fn}')")
    test_lines.append("print('REFACTOR_PASS')")
    setup["test_all.py"] = "\n".join(test_lines) + "\n"
    return {
        "id": f"train_refactor_{idx:03d}",
        "prompt": f"Rename `{old_fn}` to `{new_fn}` across `lib.py` and all `mod_*.py` files, then verify `python3 test_all.py` passes.",
        "setup_files": setup,
        "verify_cmd": "python3 test_all.py",
    }


@dataclass(frozen=True)
class ReviewCase:
    name: str
    contract: str
    before: str
    correct: str
    broken: str
    keywords: tuple[str, ...]


def review_case(pair: int) -> ReviewCase:
    size = 3 + pair // 5
    cases = (
        ReviewCase(
            "recent",
            f"Return the last {size} items in input order.",
            f"return items[max(0, len(items) - {size}):]",
            f"return items[-{size}:]",
            f"return items[:{size}]",
            ("first", "oldest", "prefix", "start"),
        ),
        ReviewCase(
            "pages",
            f"Count pages of {size} items, including a partial final page.",
            f"return sum(1 for _ in range(0, len(items), {size}))",
            f"return (len(items) + {size - 1}) // {size}",
            f"return len(items) // {size}",
            ("partial", "remainder", "round", "floor", "undercount"),
        ),
        ReviewCase(
            "qualifying",
            f"Keep scores at least {size}, preserving order and duplicates.",
            f"return list(filter(lambda score: score >= {size}, items))",
            f"return [score for score in items if score >= {size}]",
            f"return [score for score in items if score > {size}]",
            ("equal", "exclusive", "threshold", "boundary"),
        ),
        ReviewCase(
            "top_scores",
            f"Return the highest {size} scores in descending order without changing the input.",
            f"return sorted(items)[::-1][:{size}]",
            f"return sorted(items, reverse=True)[:{size}]",
            f"items.sort(reverse=True)\n    return items[:{size}]",
            ("mutat", "in place", "in-place", "modif", "side effect"),
        ),
        ReviewCase(
            "batch_totals",
            f"Sum each consecutive group of {size} items, including the last short group.",
            f"return [sum(items[i:i+{size}]) for i in range(0, len(items), {size})]",
            f"return list(map(sum, (items[i:i+{size}] for i in range(0, len(items), {size}))))",
            f"return [sum(items[i:i+{size}]) for i in range(0, len(items), {size + 1})]",
            ("skip", "stride", "step", "gap", "drop"),
        ),
    )
    return cases[pair % len(cases)]


def make_review_task(idx: int, clean: bool) -> dict[str, object]:
    case = review_case(idx // 8)
    path = f"src/{case.name}.py"
    header = f'def {case.name}(items: list[int]) -> {"int" if case.name == "pages" else "list[int]"}:\n    """{case.contract}"""\n    '
    before = header + case.before + "\n"
    after = header + (case.correct if clean else case.broken) + "\n"
    patch = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    )
    return {
        "id": f"train_review_{'clean' if clean else 'bug'}_{idx:03d}",
        "prompt": (
            f"Review `changes.diff` and `{path}` for real bugs. Do not edit files. "
            'Return JSON: {"findings": [{"file": "...", "severity": "P0|P1|P2", "summary": "..."}]}. '
            'If clean, return {"findings": []}.'
        ),
        "setup_files": {
            path: after,
            "changes.diff": f"diff --git a/{path} b/{path}\n" + "".join(patch),
        },
        "expected_findings": []
        if clean
        else [{"file": path, "keywords": list(case.keywords)}],
        "is_clean_control": clean,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("training/runs/tasks_train.json"))
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tasks = []
    for i in range(args.count):
        kind = i % 4
        if kind == 0:
            tasks.append(make_log_task(i, rng))
        elif kind == 1:
            tasks.append(make_bugfix_task(i, rng))
        elif kind == 2:
            tasks.append(make_refactor_task(i, rng))
        else:
            tasks.append(make_review_task(i, clean=(i % 8 == 7)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    suite = {"name": f"seffle-synth-train-n{len(tasks)}", "tasks": tasks}
    args.out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    reviews = [task for task in tasks if "expected_findings" in task]
    distinct = {json.dumps(task["setup_files"], sort_keys=True) for task in reviews}
    print(
        f"Wrote {len(tasks)} training tasks to {args.out} ({len(distinct)} distinct review inputs out of {len(reviews)})"
    )


if __name__ == "__main__":
    main()
