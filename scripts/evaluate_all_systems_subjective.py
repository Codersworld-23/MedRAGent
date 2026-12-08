"""Build a paired Phase D comparison from the frozen baseline and advanced runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_advanced_subjective import citation_faithfulness, retrieval_metrics


BASELINE_SYSTEMS = ("llm_only", "bm25", "dense", "hybrid")
ADVANCED_SYSTEMS = ("iterative", "corrective", "hierarchical", "controller")
PAIRED_METRICS = (
    "hit_at_5",
    "recall_at_5",
    "mrr",
    "citation_faithfulness",
    "latency_ms",
    "abstention",
    "reference_token_f1",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def row_metrics(row: dict[str, Any]) -> dict[str, float | None]:
    retrieval = row.get("retrieval_metrics") or row.get("retrieval_metrics_at_k") or {}
    calculated = retrieval_metrics(
        row.get("retrieved_chunk_ids", []),
        row.get("expected_doc_ids", []),
    )
    faithfulness = row.get("citation_faithfulness")
    if faithfulness is None:
        faithfulness = citation_faithfulness(
            row.get("answer", ""),
            row.get("citations", []),
            row.get("retrieval_results", []),
        )
    return {
        "hit_at_5": retrieval.get("hit", calculated["hit"]),
        "recall_at_5": retrieval.get("recall", calculated["recall"]),
        "mrr": retrieval.get("mrr", calculated["mrr"]),
        "citation_faithfulness": faithfulness,
        "latency_ms": row.get("latency_ms"),
        "abstention": float(row.get("evidence_status") == "abstained"),
        "reference_token_f1": row.get("reference_token_f1"),
    }


def summarize(system_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = [row_metrics(row) for row in system_rows.values()]
    labeled = [item for item in values if item["hit_at_5"] is not None]
    return {
        "questions": len(values),
        "retrieval_labeled_questions": len(labeled),
        "hit_rate_at_5": (
            round(sum(item["hit_at_5"] or 0.0 for item in labeled) / len(labeled), 4)
            if labeled
            else None
        ),
        "recall_at_5": (
            round(sum(item["recall_at_5"] or 0.0 for item in labeled) / len(labeled), 4)
            if labeled
            else None
        ),
        "mrr": (
            round(sum(item["mrr"] or 0.0 for item in labeled) / len(labeled), 4)
            if labeled
            else None
        ),
        "citation_faithfulness_lexical": round(
            sum(item["citation_faithfulness"] or 0.0 for item in values) / len(values), 4
        ),
        "mean_latency_ms": round(
            sum(item["latency_ms"] or 0.0 for item in values) / len(values), 3
        ),
        "abstention_rate": round(
            sum(item["abstention"] or 0.0 for item in values) / len(values), 4
        ),
        "mean_reference_token_f1": round(
            sum(item["reference_token_f1"] or 0.0 for item in values) / len(values), 4
        ),
    }


def paired_comparison(
    system_rows: dict[str, dict[str, Any]],
    baseline_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    system_values = {qid: row_metrics(row) for qid, row in system_rows.items()}
    baseline_values = {qid: row_metrics(row) for qid, row in baseline_rows.items()}
    question_ids = sorted(set(system_values) & set(baseline_values))
    pairs: dict[str, list[tuple[float, float]]] = {name: [] for name in PAIRED_METRICS}
    for question_id in question_ids:
        for metric in PAIRED_METRICS:
            candidate = system_values[question_id][metric]
            baseline = baseline_values[question_id][metric]
            if candidate is not None and baseline is not None:
                pairs[metric].append((float(candidate), float(baseline)))

    result: dict[str, Any] = {"paired_questions": len(question_ids), "metrics": {}}
    for metric, observations in pairs.items():
        differences = [
            baseline - candidate if metric == "latency_ms" else candidate - baseline
            for candidate, baseline in observations
        ]
        result["metrics"][metric] = {
            "n": len(observations),
            "mean_paired_delta": (
                round(sum(differences) / len(differences), 5) if differences else None
            ),
            "wins_ties_losses": {
                "system_better": sum(delta > 0 for delta in differences),
                "tie": sum(delta == 0 for delta in differences),
                "hybrid_better": sum(delta < 0 for delta in differences),
            },
            "delta_note": (
                "Hybrid latency minus system latency; positive favors the system."
                if metric == "latency_ms"
                else "System minus hybrid; positive favors the system."
            ),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "subjective_baseline"
        / "test_frozen_2026-12-07",
    )
    parser.add_argument(
        "--advanced-dir",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "phase_d"
        / "step_d2_test_frozen_2026-12-08",
    )
    parser.add_argument(
        "--d1-report",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "analysis" / "step_d1_fusion_ablation.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "phase_d"
        / "subjective_phase_d_comparison.json",
    )
    args = parser.parse_args()

    benchmark_path = (
        PROJECT_ROOT / "datasets" / "subjective" / "textbook_subjective_benchmark_v1_test.jsonl"
    )
    benchmark = load_jsonl(benchmark_path)
    question_ids = [item["question_id"] for item in benchmark]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Frozen benchmark contains duplicate question IDs")

    systems: dict[str, dict[str, dict[str, Any]]] = {}
    for system in BASELINE_SYSTEMS:
        rows = load_jsonl(args.baseline_dir / f"{system}.jsonl")
        systems[system] = {row["question_id"]: row for row in rows}
    for system in ADVANCED_SYSTEMS:
        rows = load_jsonl(args.advanced_dir / f"{system}.jsonl")
        systems[system] = {row["question_id"]: row for row in rows}

    for system, rows in systems.items():
        missing = [question_id for question_id in question_ids if question_id not in rows]
        if missing:
            raise ValueError(
                f"{system} has {len(missing)} missing frozen-test results; "
                "run the evaluation to completion before comparing"
            )
        systems[system] = {question_id: rows[question_id] for question_id in question_ids}

    if not args.d1_report.exists():
        raise FileNotFoundError(f"Missing completed D.1 ablation report: {args.d1_report}")
    d1_report = json.loads(args.d1_report.read_text(encoding="utf-8"))
    hybrid_rows = systems["hybrid"]
    paired = {
        system: paired_comparison(rows, hybrid_rows)
        for system, rows in systems.items()
        if system != "hybrid"
    }
    report = {
        "benchmark": str(benchmark_path),
        "question_count": len(question_ids),
        "paired_baseline": "hybrid",
        "systems": {
            name: summarize(rows) for name, rows in systems.items()
        },
        "paired_vs_hybrid": paired,
        "step_d1_dev_ablation": {
            "question_count": 360,
            "best_hit_recall": "rrf_weighted_0.3_0.7",
            "best_mrr": "rrf_equal_1.0_1.0",
            "results": d1_report,
            "note": "D.1 uses 360 dev questions and is not pooled with the frozen 100-question test.",
        },
        "evaluation_notes": [
            "Paired deltas compare identical question IDs from the frozen test set.",
            "Reference token F1 and citation faithfulness are lexical diagnostics, not expert clinical judgments.",
            "Hit, recall, and MRR are computed only for the 90 in-corpus labeled questions.",
            "Positive paired delta favors the advanced system; latency uses hybrid minus system.",
            "The controller's four-call budget counts retrieval operations, not evidence-grading or final-generation requests.",
            "The multi-textbook hierarchy groups source textbook parents; it is separate from the legacy single-DSM-5 RAPTOR index.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"report": str(args.output), "systems": report["systems"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
