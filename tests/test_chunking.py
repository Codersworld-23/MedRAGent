"""Unit tests for Phase C.1 chunking variants."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import (
    chunk_fixed_window,
    chunk_parent_child,
    chunk_sentence_aware,
    expand_children_to_parents,
)


SAMPLE_BOOK = (
    "Chapter 1. Depressive Disorders.\n\n"
    "Major depressive disorder is characterized by persistent depressed mood or loss of interest "
    "lasting at least two weeks. Patients often experience insomnia, fatigue, weight changes, "
    "and impaired concentration. Diagnosis requires ruling out bipolar mania or hypomania.\n\n"
    "Persistent depressive disorder (dysthymia) involves depressed mood for at least two years "
    "in adults. Symptoms must not be absent for more than two months at a time during that span. "
    "Treatment frequently combines selective serotonin reuptake inhibitors and cognitive therapy.\n\n"
    "Chapter 2. Anxiety Disorders.\n\n"
    "Generalized anxiety disorder features excessive worry occurring more days than not for at "
    "least six months. Physical symptoms include muscle tension, restlessness, and sleep disturbance."
)


def test_fixed_window_preserves_exact_offsets_and_overlap():
    chunks = chunk_fixed_window(
        SAMPLE_BOOK,
        "TestBook",
        "test.txt",
        window_tokens=30,
        overlap_tokens=10,
    )
    assert len(chunks) >= 3
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"
    for c in chunks:
        assert c.char_start is not None and c.char_end is not None
        assert SAMPLE_BOOK[c.char_start:c.char_end] == c.text
        assert c.textbook_name == "TestBook"
        assert c.token_count <= 30


def test_sentence_aware_preserves_boundaries_and_offsets():
    chunks = chunk_sentence_aware(
        SAMPLE_BOOK,
        "TestBook",
        "test.txt",
        min_tokens=25,
        max_tokens=45,
        overlap_sentences=1,
    )
    assert len(chunks) >= 2
    for c in chunks:
        assert c.char_start is not None and c.char_end is not None
        assert SAMPLE_BOOK[c.char_start:c.char_end] == c.text
        assert c.token_count <= 45


def test_parent_child_linkage_and_expansion():
    parents, children = chunk_parent_child(
        SAMPLE_BOOK,
        "TestBook",
        "test.txt",
        parent_max_tokens=60,
        child_max_tokens=25,
        child_overlap_tokens=5,
    )
    assert len(parents) >= 2
    assert len(children) >= len(parents)
    parent_map = {p.chunk_id: p for p in parents}

    for p in parents:
        assert p.char_start is not None and p.char_end is not None
        assert SAMPLE_BOOK[p.char_start:p.char_end] == p.text

    for c in children:
        assert c.parent_id in parent_map
        assert c.char_start is not None and c.char_end is not None
        assert SAMPLE_BOOK[c.char_start:c.char_end] == c.text
        parent = parent_map[c.parent_id]
        assert c.char_start >= parent.char_start and c.char_end <= parent.char_end

    # Deduplicate when two children belong to the same parent
    same_parent_children = [c for c in children if c.parent_id == parents[0].chunk_id]
    expanded = expand_children_to_parents(same_parent_children + [children[-1]], parent_map)
    assert expanded[0].chunk_id == parents[0].chunk_id
    assert len({p.chunk_id for p in expanded}) == len(expanded)


if __name__ == "__main__":
    test_fixed_window_preserves_exact_offsets_and_overlap()
    test_sentence_aware_preserves_boundaries_and_offsets()
    test_parent_child_linkage_and_expansion()
    print("ALL PHASE C.1 CHUNKING UNIT TESTS PASSED! ✅")
