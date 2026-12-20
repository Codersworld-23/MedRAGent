"""Collect evidence-grading features on the DEV split only (used to calibrate the CRAG decline threshold).

Usage: python scripts/collect_dev_grading_features.py experiments/analysis/v3_dev_calibration/dev_grading_features.jsonl
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, faiss
from src.systems import AdvancedSystems

out = Path(sys.argv[1])
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(ROOT / "datasets/subjective/textbook_subjective_benchmark_v1_dev.jsonl", encoding="utf-8")]
if limit:
    rows = rows[:limit]
done = set()
if out.exists():
    done = {json.loads(l)["question_id"] for l in open(out, encoding="utf-8")}

sysm = AdvancedSystems()
cp = sysm.corrective_pipeline
llm = cp.llm_client

with open(out, "a", encoding="utf-8") as f:
    for i, r in enumerate(rows):
        if r["question_id"] in done:
            continue
        q = r["question"]
        t0 = time.perf_counter()
        chunks = sysm.hybrid_search(q, top_k=5)
        vec = np.asarray(sysm.embedder.embed([q]), dtype=np.float32)
        faiss.normalize_L2(vec)
        dscores, _ = sysm.dense_index.search(vec, 5)
        bm = sysm.bm25.retrieve(q, top_k=5)
        cp.llm_client = None
        lex = cp.grade_evidence(q, chunks)
        cp.llm_client, cp.use_llm_grader = llm, True   # the v2 llama3.2 grader, for comparison
        llm_grade = cp.grade_evidence(q, chunks)
        cp.use_llm_grader = False
        import re
        stop = {"how","what","why","when","where","which","who","whom","this","that","these","those","with","from","for","and","the","are","can","could","should","would","does","did","have","has","had","about","into","some","such","than","then","very","also","most","other","their","there","they"}
        words = set(re.findall(r"\b[a-zA-Z]{3,}\b", q.lower()))
        cw = {w for w in words if w not in stop} or words
        single = [len({w for w in cw if w in c.text.lower()}) / max(1, len(cw)) for c in chunks]
        comb = " ".join(c.text.lower() for c in chunks)
        coll = len({w for w in cw if w in comb}) / max(1, len(cw))
        gold = set(r.get("expected_doc_ids") or [])
        rec = {
            "question_id": r["question_id"],
            "is_control": r["question_type"] == "abstention_test",
            "question_type": r["question_type"],
            "hit5": bool(gold & {c.chunk_id for c in chunks}) if gold else None,
            "dense_top": float(dscores[0][0]),
            "dense_mean5": float(np.mean(dscores[0])),
            "bm25_top": float(bm[0].score) if bm else 0.0,
            "cov_collective": coll,
            "cov_max_single": max(single) if single else 0.0,
            "lex_status": lex.status,
            "lex_conf": lex.confidence,
            "lex_reason": lex.reason,
            "llm_status": llm_grade.status,
            "llm_conf": llm_grade.confidence,
            "secs": round(time.perf_counter() - t0, 2),
        }
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(i, rec["is_control"], rec["llm_status"], rec["lex_status"], round(rec["dense_top"], 3), rec["secs"], flush=True)
