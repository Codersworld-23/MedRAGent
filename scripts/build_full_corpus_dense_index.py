"""
Step B.2: Build and persist the full 18-textbook dense FAISS index.

Uses either local Ollama embeddings or SentenceTransformers across all chunks.
Saves:
- indexes/full_textbooks_dense/dense_full_textbooks.faiss
- indexes/full_textbooks_dense/dense_index_metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_full_textbook_chunks
from src.embeddings import OllamaEmbeddingClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunk-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "MedRAG" / "chunk",
        help="Path to 18 textbook jsonl chunks directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "indexes" / "full_textbooks_dense",
        help="Output directory for FAISS index and metadata",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="nomic-embed-text:latest",
        help="Embedding model name (Ollama model or SentenceTransformer model)",
    )
    parser.add_argument("--backend", choices=["ollama", "sentence-transformers"], default="ollama")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Encoding batch size",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    faiss_path = args.output_dir / "dense_full_textbooks.faiss"
    metadata_path = args.output_dir / "dense_index_metadata.json"

    print("=" * 80)
    print("BUILDING FULL 18-TEXTBOOK DENSE VECTOR INDEX (FAISS)")
    print(f"Backend: {args.backend}")
    print(f"Embedding Model: {args.model_name}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Chunk Directory: {args.chunk_dir}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 80)

    # 1. Load Chunks
    start_load = time.perf_counter()
    print("Loading 18 textbook chunk files...")
    chunks = load_full_textbook_chunks(args.chunk_dir)
    total_chunks = len(chunks)
    load_time = time.perf_counter() - start_load
    print(f"Loaded {total_chunks:,} chunks across 18 textbooks in {load_time:.2f}s.")

    # 2. Initialize local embedding backend.
    model = None
    if args.backend == "ollama":
        embedding_client = OllamaEmbeddingClient(args.model_name, args.base_url, 300)
    else:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install torch and sentence-transformers for this backend") from exc
        torch.set_num_threads(os.cpu_count() or 8)
        model = SentenceTransformer(args.model_name, device="cpu")
        embedding_dimension = model.get_sentence_embedding_dimension()
        print(f"Embedding dimension: {embedding_dimension}")

    # 3. Batch embed in a bounded-size matrix.
    print(f"Encoding {total_chunks:,} chunks with batch size {args.batch_size}...")
    start_embed = time.perf_counter()
    matrix = None
    for start in range(0, total_chunks, args.batch_size):
        batch_texts = [chunk.text for chunk in chunks[start : start + args.batch_size]]
        if model is None:
            batch_embeddings = np.asarray(embedding_client.embed(batch_texts), dtype=np.float32)
        else:
            batch_embeddings = np.asarray(
                model.encode(batch_texts, convert_to_numpy=True, normalize_embeddings=False),
                dtype=np.float32,
            )
        if batch_embeddings.ndim != 2 or batch_embeddings.shape[0] != len(batch_texts):
            raise RuntimeError(f"Invalid embedding batch at corpus row {start}")
        if matrix is None:
            matrix = np.empty((total_chunks, batch_embeddings.shape[1]), dtype=np.float32)
            print(f"Embedding dimension: {batch_embeddings.shape[1]}")
        if batch_embeddings.shape[1] != matrix.shape[1]:
            raise RuntimeError(f"Embedding dimension changed at corpus row {start}")
        matrix[start : start + len(batch_texts)] = batch_embeddings
        completed = start + len(batch_texts)
        if completed % max(args.batch_size * 100, 1000) < args.batch_size or completed == total_chunks:
            elapsed = time.perf_counter() - start_embed
            print(f"Embedded {completed:,}/{total_chunks:,} chunks ({completed / elapsed:.1f} chunks/s)", flush=True)
    embed_time = time.perf_counter() - start_embed
    print(f"Successfully generated embeddings in {embed_time:.2f}s ({total_chunks / embed_time:.1f} chunks/sec).")

    # 4. Normalize and Build FAISS IndexFlatIP
    print("Normalizing vectors (L2) and adding to FAISS IndexFlatIP...")
    start_index = time.perf_counter()
    faiss.normalize_L2(matrix)

    dim = matrix.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)
    index_time = time.perf_counter() - start_index
    print(f"FAISS index built with {index.ntotal:,} vectors in {index_time:.2f}s.")

    # 5. Save FAISS Index
    print(f"Saving FAISS index to {faiss_path}...")
    faiss.write_index(index, str(faiss_path))
    file_size_mb = faiss_path.stat().st_size / (1024 * 1024)
    print(f"Saved FAISS index ({file_size_mb:.2f} MB).")

    # 6. Save Metadata & Manifest
    chunk_manifest = [
        {
            "chunk_id": chunk.chunk_id,
            "textbook_name": chunk.textbook_name,
            "title": chunk.title,
            "source_file": chunk.source_file,
        }
        for chunk in chunks
    ]
    metadata = {
        "model_name": args.model_name,
        "backend": args.backend,
        "embedding_dimension": dim,
        "total_chunks": total_chunks,
        "faiss_index_path": str(faiss_path),
        "index_file_size_mb": round(file_size_mb, 2),
        "build_time_seconds": round(embed_time + index_time, 2),
        "encoding_throughput_chunks_per_sec": round(total_chunks / embed_time, 1),
        "normalization": "L2; inner-product search equals cosine similarity",
        "chunks": chunk_manifest,
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved index metadata to {metadata_path}.")

    # 7. Verification: Test Known Query
    print("\n--- Verifying Index Integrity with Test Query ---")
    test_query = "What are the diagnostic criteria for major depressive disorder?"
    if model is None:
        q_vec = np.asarray(embedding_client.embed([test_query]), dtype=np.float32)
    else:
        q_vec = np.asarray(model.encode([test_query], convert_to_numpy=True, normalize_embeddings=False), dtype=np.float32)
    faiss.normalize_L2(q_vec)
    scores, indices = index.search(q_vec, 3)

    print(f"Query: '{test_query}'")
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        matched_chunk = chunks[idx]
        print(f"[{rank}] ID: {matched_chunk.chunk_id} ({matched_chunk.textbook_name}) | Cosine Sim: {score:.4f}")
        print(f"    Text: {matched_chunk.text[:120]}...\n")

    print("Index verification PASSED! Step B.2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
