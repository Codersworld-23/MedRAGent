"""Apply the post-generation answer verifier (src/verify.py) to a finished run: "high-safety mode".

Every answer sentence that the retrieved passages do not entail (NLI, nli-deberta-v3-small,
P(entailment) >= threshold) is removed. If no sentence survives, the answer becomes an abstention.
LLM-only rows are copied unchanged (they have no passages to verify against).

Usage:
    python scripts/apply_answer_verification.py --run-dir experiments/results/v3/test \
        --out-dir experiments/results/v3/test_verified
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.verify import AnswerVerifier  # noqa: E402

RAG_SYSTEMS = ("bm25", "dense", "hybrid", "iterative", "corrective", "hierarchical", "controller")
DECLINE = "I cannot provide a reliable answer from the retrieved evidence."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    llm_only = args.run_dir / "llm_only.jsonl"
    if llm_only.exists():
        shutil.copy2(llm_only, args.out_dir / "llm_only.jsonl")
        scored = args.run_dir / "ragchecker" / "llm_only.jsonl"
        if scored.exists():
            (args.out_dir / "ragchecker").mkdir(exist_ok=True)
            shutil.copy2(scored, args.out_dir / "ragchecker" / "llm_only.jsonl")

    verifier = AnswerVerifier(threshold=args.threshold)
    for system in RAG_SYSTEMS:
        source = args.run_dir / f"{system}.jsonl"
        if not source.exists():
            print(f"skip {system}: missing", flush=True)
            continue
        rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
        kept = total = declined = 0
        with (args.out_dir / f"{system}.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                row = dict(row)
                if row.get("evidence_status") != "abstained":
                    passages = [c.get("text", "") for c in row.get("retrieval_results") or []]
                    result = verifier.verify(row.get("answer", ""), passages)
                    kept += len(result.kept)
                    total += len(result.kept) + len(result.dropped)
                    row["verification"] = {
                        "threshold": args.threshold,
                        "kept": result.kept,
                        "dropped": result.dropped,
                        "scores": result.scores,
                        "unverified_answer": row.get("answer", ""),
                    }
                    if result.kept:
                        row["answer"] = result.answer
                    else:
                        declined += 1
                        row["answer"] = DECLINE
                        row["evidence_status"] = "abstained"
                        row["citations"] = []
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{system}: kept {kept}/{total} sentences; {declined} answers declined after verification", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
