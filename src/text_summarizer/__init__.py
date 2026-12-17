"""DistilBART text summarization and optional BERT-NER package."""

from text_summarizer.config import SummarizerConfig, detect_device
from text_summarizer.engine import SummarizerEngine, SummaryResult
from text_summarizer.formatting import (
    chunk_text,
    format_ner_spans,
    validate_length_bounds,
    validate_text,
)

__all__ = [
    "SummarizerConfig",
    "SummarizerEngine",
    "SummaryResult",
    "chunk_text",
    "detect_device",
    "format_ner_spans",
    "validate_length_bounds",
    "validate_text",
]
