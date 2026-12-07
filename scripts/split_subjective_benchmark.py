"""Create deterministic, textbook-stratified development/test files and manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row.get("question_id") for row in records]
    if not records or any(not isinstance(qid, str) for qid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Input must contain unique question_id values")

    strata: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        control = bool(row.get("expected_abstention"))
        key = "abstention_controls" if control else str(row.get("textbook", "unknown"))
        strata[key].append(row)

    rng = random.Random(args.seed)
    test_ids: set[str] = set()
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        n_test = max(1, round(len(group) * args.test_fraction)) if len(group) > 1 else 0
        test_ids.update(row["question_id"] for row in group[:n_test])

    dev = [row for row in records if row["question_id"] not in test_ids]
    test = [row for row in records if row["question_id"] in test_ids]
    stem = args.input.with_suffix("")
    dev_path = stem.with_name(stem.name + "_dev.jsonl")
    test_path = stem.with_name(stem.name + "_test.jsonl")
    manifest_path = stem.with_name(stem.name + "_manifest.json")

    def write(path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    write(dev_path, dev)
    write(test_path, test)
    manifest = {
        "benchmark": args.input.name,
        "sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "split_seed": args.seed,
        "test_fraction": args.test_fraction,
        "stratification": "textbook; abstention controls as separate stratum",
        "development_file": dev_path.name,
        "development_count": len(dev),
        "test_file": test_path.name,
        "test_count": len(test),
        "test_question_ids": sorted(test_ids),
        "counts_by_stratum": {
            key: {
                "total": len(rows),
                "test": sum(row["question_id"] in test_ids for row in rows),
                "development": sum(row["question_id"] not in test_ids for row in rows),
            }
            for key, rows in sorted(strata.items())
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"development": str(dev_path), "development_count": len(dev), "test": str(test_path), "test_count": len(test), "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
