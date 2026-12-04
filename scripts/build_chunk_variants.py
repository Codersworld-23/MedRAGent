"""Step C.1: Build and profile all four 18-textbook chunking variants.

Variants built:
1. medrag_existing: Existing 125,847 MedRAG chunks.
2. fixed_512_64: Fixed 512-token windows with 64-token overlap.
3. sentence_300_500: Sentence-boundary-aware chunks (~300-500 tokens).
4. parent_child: Section/multi-paragraph parents (~900 tokens) + paragraph children (~180 tokens).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import (
    ChunkRecord,
    chunk_fixed_window,
    chunk_parent_child,
    chunk_sentence_aware,
    iter_raw_textbooks,
    load_variant1_medrag_chunks,
    save_chunks_jsonl,
)


def compute_variant_stats(
    name: str,
    chunks: list[ChunkRecord],
    output_path: Path,
    build_time_sec: float,
) -> dict[str, Any]:
    """Compute Step C.1/C.2 corpus statistics for a chunk variant."""
    token_lengths = np.array([c.token_count for c in chunks], dtype=np.int32)
    seen_hashes: set[str] = set()
    dup_count = 0
    for c in chunks:
        h = hashlib.sha256(c.text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dup_count += 1
        else:
            seen_hashes.add(h)

    disk_mb = output_path.stat().st_size / (1024 * 1024) if output_path.exists() else 0.0
    return {
        "variant": name,
        "chunk_count": len(chunks),
        "duplicate_text_count": dup_count,
        "duplicate_rate_pct": round((dup_count / max(1, len(chunks))) * 100.0, 3),
        "avg_tokens": round(float(np.mean(token_lengths)), 2) if len(chunks) else 0.0,
        "p50_tokens": int(np.percentile(token_lengths, 50)) if len(chunks) else 0,
        "p90_tokens": int(np.percentile(token_lengths, 90)) if len(chunks) else 0,
        "min_tokens": int(np.min(token_lengths)) if len(chunks) else 0,
        "max_tokens": int(np.max(token_lengths)) if len(chunks) else 0,
        "disk_size_mb": round(disk_mb, 2),
        "build_time_sec": round(build_time_sec, 2),
        "has_source_offsets": all(c.char_start is not None and c.char_end is not None for c in chunks[:50]),
        "output_path": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "MedQA" / "textbooks" / "en",
    )
    parser.add_argument(
        "--medrag-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "MedRAG" / "chunk",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "chunk_variants",
    )
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "analysis" / "chunk_variants_summary.json",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}

    # 1. Variant 1: Existing MedRAG Chunks
    print("[1/4] Processing Variant 1: medrag_existing...")
    t0 = time.perf_counter()
    v1_chunks = load_variant1_medrag_chunks(args.medrag_dir)
    v1_path = args.out_dir / "variant1_medrag_existing.jsonl"
    save_chunks_jsonl(v1_chunks, v1_path)
    summary["variant1_medrag_existing"] = compute_variant_stats(
        "variant1_medrag_existing", v1_chunks, v1_path, time.perf_counter() - t0
    )

    # Load all 18 raw textbooks once in memory (~98 MB total)
    raw_books = list(iter_raw_textbooks(args.raw_dir))

    # 2. Variant 2: Fixed 512-token window, 64-token overlap
    print("[2/4] Building Variant 2: fixed_512_64...")
    t0 = time.perf_counter()
    v2_chunks: list[ChunkRecord] = []
    for name, path, text in raw_books:
        v2_chunks.extend(chunk_fixed_window(text, name, str(path)))
    v2_path = args.out_dir / "variant2_fixed_512_64.jsonl"
    save_chunks_jsonl(v2_chunks, v2_path)
    summary["variant2_fixed_512_64"] = compute_variant_stats(
        "variant2_fixed_512_64", v2_chunks, v2_path, time.perf_counter() - t0
    )

    # 3. Variant 3: Sentence-boundary-aware (~300-500 tokens)
    print("[3/4] Building Variant 3: sentence_300_500...")
    t0 = time.perf_counter()
    v3_chunks: list[ChunkRecord] = []
    for name, path, text in raw_books:
        v3_chunks.extend(chunk_sentence_aware(text, name, str(path)))
    v3_path = args.out_dir / "variant3_sentence_300_500.jsonl"
    save_chunks_jsonl(v3_chunks, v3_path)
    summary["variant3_sentence_300_500"] = compute_variant_stats(
        "variant3_sentence_300_500", v3_chunks, v3_path, time.perf_counter() - t0
    )

    # 4. Variant 4: Parent-Child chunks
    print("[4/4] Building Variant 4: parent_child...")
    t0 = time.perf_counter()
    v4_parents: list[ChunkRecord] = []
    v4_children: list[ChunkRecord] = []
    for name, path, text in raw_books:
        parents, children = chunk_parent_child(text, name, str(path))
        v4_parents.extend(parents)
        v4_children.extend(children)
    v4_elapsed = time.perf_counter() - t0
    v4_p_path = args.out_dir / "variant4_parents.jsonl"
    v4_c_path = args.out_dir / "variant4_children.jsonl"
    save_chunks_jsonl(v4_parents, v4_p_path)
    save_chunks_jsonl(v4_children, v4_c_path)
    summary["variant4_parents"] = compute_variant_stats(
        "variant4_parents", v4_parents, v4_p_path, v4_elapsed
    )
    summary["variant4_children"] = compute_variant_stats(
        "variant4_children", v4_children, v4_c_path, v4_elapsed
    )

    args.stats_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"{'Variant':<26} | {'Chunks':>9} | {'Avg Tok':>8} | {'P90 Tok':>8} | {'Dup %':>7} | {'Disk MB':>8} | {'Time(s)':>7}")
    print("-" * 100)
    for key, stats in summary.items():
        print(
            f"{key:<26} | {stats['chunk_count']:>9,} | {stats['avg_tokens']:>8.1f} | "
            f"{stats['p90_tokens']:>8} | {stats['duplicate_rate_pct']:>6.2f}% | "
            f"{stats['disk_size_mb']:>8.2f} | {stats['build_time_sec']:>7.2f}"
        )
    print("=" * 100)
    print(f"Summary saved to: {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
