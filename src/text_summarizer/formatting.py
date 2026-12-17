"""Input validation, long-text chunking, and lossless NER span formatting."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def validate_text(text: str | None, *, min_chars: int = 50) -> str:
    """Trim input text and verify it meets the minimum character threshold."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")
    if len(cleaned) < min_chars:
        raise ValueError(
            f"Input text is too short ({len(cleaned)} characters). "
            f"Provide at least {min_chars} characters for a meaningful summary."
        )
    return cleaned


def validate_length_bounds(
    min_length: int,
    max_length: int,
    *,
    min_allowed: int = 10,
    max_allowed: int = 512,
) -> tuple[int, int]:
    """Validate summary length bounds before calling the summarization model."""
    min_val = int(min_length)
    max_val = int(max_length)
    if min_val < min_allowed:
        raise ValueError(f"min_length must be at least {min_allowed} (got {min_val}).")
    if max_val > max_allowed:
        raise ValueError(f"max_length must be at most {max_allowed} (got {max_val}).")
    if min_val >= max_val:
        raise ValueError(
            f"min_length ({min_val}) must be strictly less than max_length ({max_val})."
        )
    return min_val, max_val


def chunk_text(text: str, *, max_words: int = 700) -> list[str]:
    """Split long text into sentence-aware chunks bounded by ``max_words``.

    DistilBART has a 1,024-token context window. Keeping chunks around ~700 words
    prevents silent truncation or token-limit crashes on long articles.
    """
    if max_words <= 0:
        raise ValueError(f"max_words must be positive (got {max_words}).")

    cleaned = text.strip()
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = sentence.split()
        if len(sentence_words) > max_words:
            # Flush any buffered sentences, then split the oversized sentence by word slices.
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_words = 0
            for idx in range(0, len(sentence_words), max_words):
                chunks.append(" ".join(sentence_words[idx : idx + max_words]))
            continue

        if current_words + len(sentence_words) > max_words and current_parts:
            chunks.append(" ".join(current_parts))
            current_parts = [sentence]
            current_words = len(sentence_words)
        else:
            current_parts.append(sentence)
            current_words += len(sentence_words)

    if current_parts:
        chunks.append(" ".join(current_parts))

    return chunks


def format_ner_spans(
    text: str,
    entities: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str | None]]:
    """Convert raw Hugging Face NER outputs into lossless Gradio HighlightedText tuples.

    Entities are filtered for valid bounds, sorted by ascending ``start`` (breaking ties
    in favor of longer spans), and any overlapping spans are skipped so the concatenated
    text segments always reconstruct ``text`` verbatim.
    """
    if not text:
        return []

    text_len = len(text)
    normalized: list[tuple[int, int, str]] = []
    for entity in entities:
        start = entity.get("start")
        end = entity.get("end")
        label = entity.get("entity_group") or entity.get("entity")
        if start is None or end is None or not label:
            continue
        start_i = max(0, int(start))
        end_i = min(text_len, int(end))
        if start_i >= end_i:
            continue
        normalized.append((start_i, end_i, str(label)))

    normalized.sort(key=lambda item: (item[0], -(item[1] - item[0])))

    segments: list[tuple[str, str | None]] = []
    cursor = 0
    for start_i, end_i, label in normalized:
        if start_i < cursor:
            # Skip overlapping span to preserve lossless, non-duplicated slicing.
            continue
        if start_i > cursor:
            segments.append((text[cursor:start_i], None))
        segments.append((text[start_i:end_i], label))
        cursor = end_i

    if cursor < text_len:
        segments.append((text[cursor:], None))

    return segments
