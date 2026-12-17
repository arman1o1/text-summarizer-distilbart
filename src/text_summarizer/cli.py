"""Command-line interface for launching the Gradio UI or running headless summarization."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from text_summarizer.config import (
    DEFAULT_NER_MODEL,
    DEFAULT_SUMMARIZER_MODEL,
    SummarizerConfig,
)
from text_summarizer.engine import SummarizerEngine
from text_summarizer.formatting import validate_length_bounds


def _configure_utf8_streams() -> None:
    """Avoid cp1252 UnicodeEncodeError when model output is printed on Windows."""
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or ""
        if encoding.lower() != "utf-8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``text-summarizer``."""
    parser = argparse.ArgumentParser(
        prog="text-summarizer",
        description=(
            "Run the DistilBART + BERT-NER Gradio web app or summarize text directly from the CLI."
        ),
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_SUMMARIZER_MODEL,
        help=f"Hugging Face summarization model ID (default: {DEFAULT_SUMMARIZER_MODEL}).",
    )
    parser.add_argument(
        "--ner-model-id",
        default=DEFAULT_NER_MODEL,
        help=f"Hugging Face NER model ID (default: {DEFAULT_NER_MODEL}).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="Summarize this text directly in headless CLI mode instead of starting Gradio.",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=30,
        help="Minimum summary length in tokens (default: 30).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=130,
        help="Maximum summary length in tokens (default: 130).",
    )
    parser.add_argument(
        "--ner",
        action="store_true",
        help="Include BERT-NER entity extraction in headless --text mode.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host address for the Gradio server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio server (default: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    engine: SummarizerEngine | None = None,
) -> int:
    """Entry point for the ``text-summarizer`` CLI and root ``app.py``."""
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        min_length, max_length = validate_length_bounds(args.min_length, args.max_length)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    config = SummarizerConfig(
        model_id=args.model_id,
        ner_model_id=args.ner_model_id,
        default_min_length=min_length,
        default_max_length=max_length,
        device=args.device,
    )
    active_engine = engine or SummarizerEngine(config)

    if args.text is not None:
        try:
            result = active_engine.summarize(
                args.text,
                min_length=min_length,
                max_length=max_length,
                include_ner=args.ner,
            )
        except ValueError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 2
        except RuntimeError as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1

        print(result.summary)
        if args.ner:
            labeled = [(span, label) for span, label in result.entities if label is not None]
            if labeled:
                print("\nEntities:")
                for span, label in labeled:
                    print(f"  - {span} [{label}]")
        return 0

    from text_summarizer.ui import build_interface

    try:
        demo = build_interface(active_engine)
    except RuntimeError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
