"""Phase C.1: Chunking variants for the 18-textbook medical corpus.

Implements four deterministic, auditable chunking strategies:
1. Variant 1 (medrag_existing): Pre-chunked MedRAG 125,847 passages.
2. Variant 2 (fixed_512_64): Fixed 512-token windows with 64-token overlap.
3. Variant 3 (sentence_300_500): Sentence-boundary-aware chunks (~300-500 tokens).
4. Variant 4 (parent_child): Section/multi-paragraph parents (~900 tokens)
   linked to paragraph/sub-paragraph children (~180 tokens) for small-to-big retrieval.

Every raw-textbook variant preserves textbook name, stable deterministic chunk IDs,
and exact character source offsets (char_start, char_end) in the original book.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.data import FULL_TEXTBOOK_NAMES, load_full_textbook_chunks

TOKEN_SPAN_RE = re.compile(r"\S+")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")
PARAGRAPH_SEP_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class ChunkRecord:
    """Normalized chunk schema shared across all Phase C.1 variants."""

    chunk_id: str
    variant: str
    textbook_name: str
    source_file: str
    text: str
    token_count: int
    char_start: int | None
    char_end: int | None
    parent_id: str | None = None
    metadata: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload["metadata"] is None:
            payload["metadata"] = {}
        return payload


def count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens deterministically."""
    return len(TOKEN_SPAN_RE.findall(text))


def _token_spans(text: str, base_offset: int = 0) -> list[tuple[int, int]]:
    """Return exact (start, end) character spans for each token in text."""
    return [
        (base_offset + match.start(), base_offset + match.end())
        for match in TOKEN_SPAN_RE.finditer(text)
    ]


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Shrink (start, end) to exclude leading and trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _split_spans_by_regex(text: str, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Split text by regex separators and return exact trimmed character spans."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in pattern.finditer(text):
        trimmed = _trim_span(text, cursor, match.start())
        if trimmed is not None:
            spans.append(trimmed)
        cursor = match.end()
    trimmed = _trim_span(text, cursor, len(text))
    if trimmed is not None:
        spans.append(trimmed)
    return spans


def _window_token_spans(
    token_spans: list[tuple[int, int]],
    window_tokens: int,
    overlap_tokens: int,
) -> list[tuple[int, int, int]]:
    """Slice token spans into (char_start, char_end, token_count) windows."""
    if window_tokens <= 0:
        raise ValueError("window_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("overlap_tokens must be in [0, window_tokens)")
    if not token_spans:
        return []

    step = window_tokens - overlap_tokens
    windows: list[tuple[int, int, int]] = []
    n_tokens = len(token_spans)
    start_idx = 0
    while start_idx < n_tokens:
        end_idx = min(start_idx + window_tokens, n_tokens)
        char_start = token_spans[start_idx][0]
        char_end = token_spans[end_idx - 1][1]
        windows.append((char_start, char_end, end_idx - start_idx))
        if end_idx >= n_tokens:
            break
        start_idx += step
    return windows


def chunk_fixed_window(
    text: str,
    textbook_name: str,
    source_file: str,
    *,
    window_tokens: int = 512,
    overlap_tokens: int = 64,
    variant_name: str = "fixed_512_64",
) -> list[ChunkRecord]:
    """Variant 2: Fixed token-window chunking with overlap and exact offsets."""
    spans = _token_spans(text)
    windows = _window_token_spans(spans, window_tokens, overlap_tokens)
    records: list[ChunkRecord] = []
    for idx, (char_start, char_end, tok_count) in enumerate(windows):
        chunk_text = text[char_start:char_end]
        records.append(
            ChunkRecord(
                chunk_id=f"{textbook_name}_v2_{idx:06d}",
                variant=variant_name,
                textbook_name=textbook_name,
                source_file=source_file,
                text=chunk_text,
                token_count=tok_count,
                char_start=char_start,
                char_end=char_end,
                metadata={"window_tokens": window_tokens, "overlap_tokens": overlap_tokens, "chunk_index": idx},
            )
        )
    return records


def _normalize_atomic_spans(
    text: str,
    raw_spans: list[tuple[int, int]],
    max_tokens: int,
    overlap_tokens: int = 32,
) -> list[tuple[int, int, int]]:
    """Ensure every span has at most max_tokens; sub-split oversized spans cleanly."""
    atomic: list[tuple[int, int, int]] = []
    safe_overlap = min(overlap_tokens, max(0, max_tokens - 1))
    for char_start, char_end in raw_spans:
        tok_spans = _token_spans(text[char_start:char_end], base_offset=char_start)
        if not tok_spans:
            continue
        if len(tok_spans) <= max_tokens:
            atomic.append((tok_spans[0][0], tok_spans[-1][1], len(tok_spans)))
        else:
            atomic.extend(_window_token_spans(tok_spans, max_tokens, safe_overlap))
    return atomic


def chunk_sentence_aware(
    text: str,
    textbook_name: str,
    source_file: str,
    *,
    min_tokens: int = 300,
    max_tokens: int = 500,
    overlap_sentences: int = 1,
    variant_name: str = "sentence_300_500",
) -> list[ChunkRecord]:
    """Variant 3: Sentence-boundary-aware chunks (~300-500 tokens)."""
    if min_tokens <= 0 or max_tokens < min_tokens:
        raise ValueError("Require 0 < min_tokens <= max_tokens")

    raw_sentences = _split_spans_by_regex(text, SENTENCE_BOUNDARY_RE)
    sentences = _normalize_atomic_spans(text, raw_sentences, max_tokens=max_tokens)
    if not sentences:
        return []

    records: list[ChunkRecord] = []
    n_sents = len(sentences)
    idx = 0
    chunk_idx = 0

    while idx < n_sents:
        start_sent = idx
        group_tokens = 0
        end_sent = idx

        while end_sent < n_sents:
            sent_tokens = sentences[end_sent][2]
            if group_tokens > 0 and group_tokens + sent_tokens > max_tokens:
                break
            group_tokens += sent_tokens
            end_sent += 1
            if group_tokens >= min_tokens and end_sent < n_sents:
                next_tokens = sentences[end_sent][2]
                if group_tokens + next_tokens > max_tokens:
                    break

        char_start = sentences[start_sent][0]
        char_end = sentences[end_sent - 1][1]
        chunk_text = text[char_start:char_end]
        records.append(
            ChunkRecord(
                chunk_id=f"{textbook_name}_v3_{chunk_idx:06d}",
                variant=variant_name,
                textbook_name=textbook_name,
                source_file=source_file,
                text=chunk_text,
                token_count=count_tokens(chunk_text),
                char_start=char_start,
                char_end=char_end,
                metadata={
                    "min_tokens": min_tokens,
                    "max_tokens": max_tokens,
                    "sentence_count": end_sent - start_sent,
                    "chunk_index": chunk_idx,
                },
            )
        )
        chunk_idx += 1

        if end_sent >= n_sents:
            break

        # Carry over at most overlap_sentences only if it keeps strict forward progress
        next_idx = max(start_sent + 1, end_sent - overlap_sentences)
        if sentences[next_idx][2] > max_tokens // 2:
            next_idx = end_sent
        idx = next_idx

    return records


def chunk_parent_child(
    text: str,
    textbook_name: str,
    source_file: str,
    *,
    parent_max_tokens: int = 900,
    child_max_tokens: int = 180,
    child_overlap_tokens: int = 30,
) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
    """Variant 4: Parent (section-level) and Child (paragraph-level) chunks."""
    if child_max_tokens <= 0 or parent_max_tokens < child_max_tokens:
        raise ValueError("Require 0 < child_max_tokens <= parent_max_tokens")

    raw_paras = _split_spans_by_regex(text, PARAGRAPH_SEP_RE)
    paragraphs = _normalize_atomic_spans(text, raw_paras, max_tokens=parent_max_tokens)
    if not paragraphs:
        return [], []

    parents: list[ChunkRecord] = []
    children: list[ChunkRecord] = []
    p_idx = 0
    c_idx = 0
    i = 0
    n_paras = len(paragraphs)

    while i < n_paras:
        p_start_idx = i
        p_tokens = 0
        while i < n_paras:
            para_tok = paragraphs[i][2]
            if p_tokens > 0 and p_tokens + para_tok > parent_max_tokens:
                break
            p_tokens += para_tok
            i += 1

        parent_start = paragraphs[p_start_idx][0]
        parent_end = paragraphs[i - 1][1]
        parent_text = text[parent_start:parent_end]
        parent_id = f"{textbook_name}_p_{p_idx:05d}"

        parents.append(
            ChunkRecord(
                chunk_id=parent_id,
                variant="parent_child_parent",
                textbook_name=textbook_name,
                source_file=source_file,
                text=parent_text,
                token_count=count_tokens(parent_text),
                char_start=parent_start,
                char_end=parent_end,
                parent_id=parent_id,
                metadata={"paragraph_count": i - p_start_idx, "parent_index": p_idx},
            )
        )

        # Build child chunks strictly within this parent's paragraphs
        sub_paras = paragraphs[p_start_idx:i]
        child_units = _normalize_atomic_spans(
            text,
            [(s, e) for s, e, _ in sub_paras],
            max_tokens=child_max_tokens,
            overlap_tokens=child_overlap_tokens,
        )

        j = 0
        while j < len(child_units):
            c_start_idx = j
            c_tokens = 0
            while j < len(child_units):
                unit_tok = child_units[j][2]
                if c_tokens > 0 and c_tokens + unit_tok > child_max_tokens:
                    break
                c_tokens += unit_tok
                j += 1

            c_start = child_units[c_start_idx][0]
            c_end = child_units[j - 1][1]
            c_text = text[c_start:c_end]
            children.append(
                ChunkRecord(
                    chunk_id=f"{textbook_name}_c_{c_idx:06d}",
                    variant="parent_child_child",
                    textbook_name=textbook_name,
                    source_file=source_file,
                    text=c_text,
                    token_count=count_tokens(c_text),
                    char_start=c_start,
                    char_end=c_end,
                    parent_id=parent_id,
                    metadata={
                        "parent_char_start": parent_start,
                        "parent_char_end": parent_end,
                        "child_index": c_idx,
                    },
                )
            )
            c_idx += 1

        p_idx += 1

    return parents, children


def load_variant1_medrag_chunks(chunk_dir: str | Path) -> list[ChunkRecord]:
    """Variant 1: Wrap existing 125,847 MedRAG chunks in the unified ChunkRecord schema."""
    raw_chunks = load_full_textbook_chunks(chunk_dir)
    return [
        ChunkRecord(
            chunk_id=c.chunk_id,
            variant="medrag_existing",
            textbook_name=c.textbook_name or c.title,
            source_file=c.source_file,
            text=c.text,
            token_count=count_tokens(c.text),
            char_start=None,
            char_end=None,
            metadata=dict(c.metadata),
        )
        for c in raw_chunks
    ]


def expand_children_to_parents(
    retrieved_children: Iterable[ChunkRecord | dict[str, Any]],
    parent_lookup: dict[str, ChunkRecord | dict[str, Any]],
    max_parents: int | None = None,
) -> list[ChunkRecord | dict[str, Any]]:
    """Expand retrieved child chunks to deduplicated parent passages preserving rank order."""
    seen_parents: set[str] = set()
    expanded: list[ChunkRecord | dict[str, Any]] = []
    for child in retrieved_children:
        pid = child.parent_id if isinstance(child, ChunkRecord) else child.get("parent_id")
        if not pid or pid in seen_parents:
            continue
        parent = parent_lookup.get(pid)
        if parent is None:
            continue
        seen_parents.add(pid)
        expanded.append(parent)
        if max_parents is not None and len(expanded) >= max_parents:
            break
    return expanded


def save_chunks_jsonl(records: Iterable[ChunkRecord], output_path: str | Path) -> int:
    """Write ChunkRecord objects to a JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.as_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_raw_textbooks(raw_dir: str | Path) -> Iterable[tuple[str, Path, str]]:
    """Yield (textbook_name, path, text) deterministically across all 18 textbooks."""
    base = Path(raw_dir)
    for name in FULL_TEXTBOOK_NAMES:
        path = base / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw textbook file: {path}")
        yield name, path, path.read_text(encoding="utf-8")
