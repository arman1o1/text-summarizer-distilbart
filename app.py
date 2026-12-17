"""Thin root launcher for the DistilBART Text Summarizer + BERT-NER app."""

from __future__ import annotations

from text_summarizer.cli import main
from text_summarizer.engine import SummarizerEngine
from text_summarizer.ui import build_interface


def create_app():
    """Create the Gradio Blocks application with lazy model loading."""
    return build_interface(SummarizerEngine())


if __name__ == "__main__":
    raise SystemExit(main())
