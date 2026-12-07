"""Paired bootstrap for lexical reference-F1 diagnostics (not correctness)."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path


def read_rows(path: Path) -> dict[str, dict]:
    return {row["question_id"]: row for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    base, cand = read_rows(args.baseline), read_rows(args.candidate)
    ids = sorted(set(base) & set(cand))
    if not ids:
        raise ValueError("No paired question IDs")
    diffs = [float(base[q]["reference_token_f1"] or 0) - float(cand[q]["reference_token_f1"] or 0) for q in ids]
    rng = random.Random(args.seed)
    means = [statistics.mean(diffs[rng.randrange(len(diffs))] for _ in diffs) for _ in range(args.samples)]
    means.sort()
    result = {
        "paired_questions": len(ids),
        "baseline_mean_reference_token_f1": round(statistics.mean(float(base[q]["reference_token_f1"] or 0) for q in ids), 4),
        "candidate_mean_reference_token_f1": round(statistics.mean(float(cand[q]["reference_token_f1"] or 0) for q in ids), 4),
        "mean_difference_baseline_minus_candidate": round(statistics.mean(diffs), 4),
        "paired_bootstrap_95ci": [round(means[int(.025 * args.samples)], 4), round(means[min(args.samples - 1, int(.975 * args.samples))], 4)],
        "bootstrap_samples": args.samples,
        "seed": args.seed,
        "metric_note": "Lexical overlap only; not a validated answer-correctness or clinical-quality measure.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
