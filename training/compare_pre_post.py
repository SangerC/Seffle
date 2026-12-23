#!/usr/bin/env python3
"""Compare PRE vs POST `seffle bench --out *.json` results side-by-side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(path: Path) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    n = len(rows)
    passed = sum(1 for r in rows if r.get("passed"))
    errors = sum(1 for r in rows if r.get("error"))
    wall_ms = sum(r.get("wall_ms", 0) for r in rows)
    rounds = sum(r.get("timing", {}).get("inspection_rounds", 0) for r in rows)
    uncached = sum(
        max(0, r.get("usage", {}).get("input_tokens", 0) - r.get("usage", {}).get("cached_input_tokens", 0))
        for r in rows
    )
    cached = sum(r.get("usage", {}).get("cached_input_tokens", 0) for r in rows)
    out_tok = sum(r.get("usage", {}).get("output_tokens", 0) for r in rows)
    trunc_b = sum(r.get("truncation_stats", {}).get("truncated_bytes", 0) for r in rows)
    return {
        "n": n,
        "passed": passed,
        "errors": errors,
        "mean_wall_s": (wall_ms / 1000.0 / n) if n else 0.0,
        "mean_rounds": (rounds / n) if n else 0.0,
        "uncached_in": uncached,
        "cached_in": cached,
        "out_tok": out_tok,
        "trunc_b": trunc_b,
        "by_task": {r["task_id"]: r for r in rows},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pre", type=Path)
    ap.add_argument("post", type=Path)
    args = ap.parse_args()

    a, b = summarize(args.pre), summarize(args.post)
    print(f"{'Metric':<22} {'PRE':>14} {'POST':>14} {'Delta':>14}")
    print("-" * 66)
    print(f"{'Solve rate':<22} {a['passed']:>11}/{a['n']:<2} {b['passed']:>11}/{b['n']:<2} {b['passed'] - a['passed']:>+14}")
    print(f"{'Runner errors':<22} {a['errors']:>14} {b['errors']:>14} {b['errors'] - a['errors']:>+14}")
    print(f"{'Mean wall (s)':<22} {a['mean_wall_s']:>14.2f} {b['mean_wall_s']:>14.2f} {b['mean_wall_s'] - a['mean_wall_s']:>+14.2f}")
    print(f"{'Mean rounds':<22} {a['mean_rounds']:>14.2f} {b['mean_rounds']:>14.2f} {b['mean_rounds'] - a['mean_rounds']:>+14.2f}")
    print(f"{'Uncached input tok':<22} {a['uncached_in']:>14,} {b['uncached_in']:>14,} {b['uncached_in'] - a['uncached_in']:>+14,}")
    print(f"{'Output tok':<22} {a['out_tok']:>14,} {b['out_tok']:>14,} {b['out_tok'] - a['out_tok']:>+14,}")
    print(f"{'Truncated bytes':<22} {a['trunc_b']:>14,} {b['trunc_b']:>14,} {b['trunc_b'] - a['trunc_b']:>+14,}")
    print("\nPer-task:")
    for tid in sorted(set(a["by_task"]) | set(b["by_task"])):
        ra, rb = a["by_task"].get(tid, {}), b["by_task"].get(tid, {})
        sa = "PASS" if ra.get("passed") else ("ERR" if ra.get("error") else "FAIL")
        sb = "PASS" if rb.get("passed") else ("ERR" if rb.get("error") else "FAIL")
        print(f"  {tid:<28} {sa:<5} ({ra.get('timing',{}).get('inspection_rounds',0)}r) -> {sb:<5} ({rb.get('timing',{}).get('inspection_rounds',0)}r)")


if __name__ == "__main__":
    main()
