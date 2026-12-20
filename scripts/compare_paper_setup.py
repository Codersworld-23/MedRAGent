"""Compare MedRAGent v4 systems with the RAGChecker paper configuration (BM25 + Llama3-8B) run on the same questions.

Paired Wilcoxon signed-rank tests on per-question RAGChecker metrics (Holm-corrected per metric across systems),
plus retrieval metrics (Hit@5, Recall@5, MRR over the 90 answerable test questions) and out-of-scope declines.

    python scripts/compare_paper_setup.py --root experiments/results/v4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluations.ragchecker_eval import holm  # noqa: E402

METRICS = [("precision", True), ("recall", True), ("f1", True), ("claim_recall", True), ("context_precision", True),
           ("context_utilization", True), ("noise_sensitivity_relevant", False), ("noise_sensitivity_irrelevant", False),
           ("hallucination", False), ("self_knowledge", False), ("faithfulness", True)]
SYSTEMS = ("hybrid", "iterative", "corrective", "controller")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval(rows: list[dict]) -> dict:
    labelled = [r for r in rows if r.get("expected_doc_ids")]
    out = {"n": len(labelled)}
    for key in ("hit", "recall", "mrr"):
        vals = [(r.get("retrieval_metrics") or r.get("retrieval_metrics_at_k") or {}).get(key, 0.0) or 0.0 for r in labelled]
        out[key] = round(sum(vals) / len(vals), 4) if vals else None
    controls = [r for r in rows if r.get("expected_abstention")]
    declined = [r for r in controls if r.get("evidence_status") == "abstained"]
    out["controls"] = len(controls)
    out["controls_declined"] = len(declined)
    return out


def main() -> int:
    from scipy.stats import wilcoxon

    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=PROJECT_ROOT / "experiments" / "results" / "v4")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "paper_setup_comparison_v4.json")
    args = p.parse_args()

    base_scored = {r["question_id"]: r for r in load(args.root / "paper_setup" / "ragchecker" / "bm25.jsonl")}
    result = {"baseline": "BM25 + llama3.1:8b (RAGChecker paper configuration) on the same 100 test questions",
              "retrieval": {"paper_bm25_llama31_8b": retrieval(load(args.root / "paper_setup" / "bm25.jsonl"))},
              "tests": {}}
    raw_p: dict[str, dict[str, float]] = {m: {} for m, _ in METRICS}
    for system in SYSTEMS:
        result["retrieval"][system] = retrieval(load(args.root / "test" / f"{system}.jsonl"))
        scored = {r["question_id"]: r for r in load(args.root / "test" / "ragchecker" / f"{system}.jsonl")}
        result["tests"][system] = {}
        for metric, higher in METRICS:
            pairs = [(scored[q][metric], base_scored[q][metric]) for q in scored
                     if q in base_scored and scored[q].get(metric) is not None and base_scored[q].get(metric) is not None]
            diffs = [a - b for a, b in pairs]
            pv = 1.0 if not diffs or all(d == 0 for d in diffs) else float(wilcoxon(diffs).pvalue)
            mean_delta = 100 * sum(diffs) / len(diffs) if diffs else 0.0
            better = mean_delta > 0 if higher else mean_delta < 0
            result["tests"][system][metric] = {"n": len(diffs), "mean_delta_points": round(mean_delta, 1),
                                               "ours_better": better, "p_value": round(pv, 6)}
            raw_p[metric][system] = pv
    for metric, ps in raw_p.items():
        for system, adj in holm(ps).items():
            result["tests"][system][metric]["p_holm"] = round(adj, 6)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["retrieval"], indent=1))
    for system in SYSTEMS:
        print(f"\n{system}")
        for metric, t in result["tests"][system].items():
            flag = "BETTER" if t["ours_better"] else "worse "
            sig = "*" if t["p_holm"] < 0.05 else " "
            print(f"  {metric:30s} {flag} d={t['mean_delta_points']:+6.1f} n={t['n']:3d} p_holm={t['p_holm']:.4f}{sig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
