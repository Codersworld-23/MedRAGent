"""Freeze available chunk provenance fields without inventing edition/section metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-manifest", type=Path, default=Path("experiments/manifests/full_textbook_corpus_manifest.json"))
    parser.add_argument("--variant-summary", type=Path, default=Path("experiments/analysis/chunk_variants_summary.json"))
    parser.add_argument("--out", type=Path, default=Path("experiments/manifests/chunk_metadata_manifest.json"))
    args = parser.parse_args()
    corpus = json.loads(args.corpus_manifest.read_text(encoding="utf-8"))
    variants = json.loads(args.variant_summary.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "chunk_metadata_v1",
        "corpus_manifest": str(args.corpus_manifest),
        "corpus_manifest_sha256": hashlib.sha256(args.corpus_manifest.read_bytes()).hexdigest(),
        "corpus_version": corpus.get("manifest_version"),
        "textbook_count": corpus.get("textbook_count"),
        "chunk_count": corpus.get("total_chunk_count"),
        "available_provenance": ["chunk_id", "textbook_name", "title", "source_file", "source_file_sha256", "char_start", "char_end", "token_count", "variant", "parent_id"],
        "source_textbooks": [
            {"name": book["name"], "corpus_file": book["file"], "sha256": book["sha256"], "chunk_count": book["chunk_count"]}
            for book in corpus["textbooks"]
        ],
        "raw_text_variant_offset_coverage": {
            name: stats["has_source_offsets"]
            for name, stats in variants.items()
        },
        "unavailable_unverified_fields": ["edition", "specialty taxonomy", "chapter", "section"],
        "hierarchy_note": "No chapter/section hierarchy is inferred from single-title chunk metadata. Parent-child links are available only for the generated parent_child variant.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
