"""Unit tests for input validation, chunking, and lossless NER span formatting."""

import pytest

from text_summarizer.formatting import (
    chunk_text,
    format_ner_spans,
    validate_length_bounds,
    validate_text,
)


def test_validate_text_rejects_empty_and_padded_short_strings() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_text("   \n\t  ")

    padded_short = "   hello world   " + (" " * 60)
    with pytest.raises(ValueError, match="too short"):
        validate_text(padded_short, min_chars=50)


def test_validate_text_trims_valid_input() -> None:
    raw = "   " + ("DistilBART summarizes articles quickly. " * 3) + "   "
    cleaned = validate_text(raw, min_chars=50)
    assert cleaned == raw.strip()


def test_validate_length_bounds_rejects_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="strictly less"):
        validate_length_bounds(80, 50)
    with pytest.raises(ValueError, match="strictly less"):
        validate_length_bounds(60, 60)
    with pytest.raises(ValueError, match="at least 10"):
        validate_length_bounds(5, 60)
    with pytest.raises(ValueError, match="at most 512"):
        validate_length_bounds(30, 600)


def test_validate_length_bounds_accepts_valid_pair() -> None:
    assert validate_length_bounds(30, 130) == (30, 130)


def test_chunk_text_keeps_short_text_single_chunk() -> None:
    text = "Short article with only a few words."
    assert chunk_text(text, max_words=50) == [text]


def test_chunk_text_splits_long_multi_sentence_input() -> None:
    sentences = [f"Sentence {i} contains exactly six words here." for i in range(10)]
    text = " ".join(sentences)
    chunks = chunk_text(text, max_words=20)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 20 for c in chunks)
    assert " ".join(chunks) == text


def test_chunk_text_handles_oversized_single_sentence() -> None:
    giant = " ".join(f"word{i}" for i in range(45))
    chunks = chunk_text(giant, max_words=20)
    assert [len(c.split()) for c in chunks] == [20, 20, 5]


def test_format_ner_spans_handles_unsorted_and_overlapping_entities_losslessly() -> None:
    text = "Google announced Gemini in California."
    raw_entities = [
        {"start": 17, "end": 23, "entity_group": "MISC"},
        {"start": 0, "end": 6, "entity_group": "ORG"},
        {"start": 4, "end": 10, "entity_group": "ORG"},  # overlaps "Google"
        {"start": 27, "end": 37, "entity_group": "LOC"},
        {"start": 10, "end": 10, "entity_group": "ORG"},  # zero-width ignored
    ]
    spans = format_ner_spans(text, raw_entities)
    reconstructed = "".join(segment for segment, _ in spans)
    assert reconstructed == text
    assert spans == [
        ("Google", "ORG"),
        (" announced ", None),
        ("Gemini", "MISC"),
        (" in ", None),
        ("California", "LOC"),
        (".", None),
    ]


def test_format_ner_spans_empty_entities_returns_plain_text() -> None:
    text = "No named entities here."
    assert format_ner_spans(text, []) == [(text, None)]
