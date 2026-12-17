"""Unit tests for the text-summarizer CLI entrypoint."""

from typing import Any

import pytest

from text_summarizer.cli import build_parser, main
from text_summarizer.config import SummarizerConfig
from text_summarizer.engine import SummarizerEngine


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.model_id == "sshleifer/distilbart-cnn-12-6"
    assert args.ner_model_id == "dslim/bert-base-NER"
    assert args.device == "auto"
    assert args.host == "127.0.0.1"
    assert args.port == 7860
    assert args.share is False
    assert args.text is None


def test_cli_headless_text_mode_with_ner(capsys: pytest.CaptureFixture[str]) -> None:
    def fake_summarizer(text: str, **kwargs: Any) -> list[dict[str, str]]:
        return [{"summary_text": "OpenAI and Google build models in California."}]

    def fake_ner(text: str) -> list[dict[str, Any]]:
        return [
            {"start": 0, "end": 6, "entity_group": "ORG"},
            {"start": 11, "end": 17, "entity_group": "ORG"},
        ]

    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20),
        summarizer_fn=fake_summarizer,
        ner_fn=fake_ner,
    )
    exit_code = main(
        [
            "--text",
            "OpenAI and Google continue to train compact language models in California.",
            "--min-length",
            "15",
            "--max-length",
            "60",
            "--ner",
        ],
        engine=engine,
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "OpenAI and Google build models in California." in captured.out
    assert "OpenAI [ORG]" in captured.out
    assert "Google [ORG]" in captured.out


def test_cli_headless_returns_error_code_on_invalid_bounds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20),
        summarizer_fn=lambda text, **kw: [{"summary_text": "unused"}],
    )
    exit_code = main(
        [
            "--text",
            "A sufficiently long article body that passes the minimum character check.",
            "--min-length",
            "90",
            "--max-length",
            "50",
        ],
        engine=engine,
    )
    captured = capsys.readouterr()
    assert exit_code == 2
    assert "strictly less" in captured.err


def test_cli_headless_returns_error_code_on_runtime_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def failing_summarizer(text: str, **kw: Any) -> list[dict[str, str]]:
        raise RuntimeError("Missing optional app dependencies.")

    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20),
        summarizer_fn=failing_summarizer,
    )
    exit_code = main(
        [
            "--text",
            "A sufficiently long article body that passes the minimum character check.",
            "--min-length",
            "15",
            "--max-length",
            "50",
        ],
        engine=engine,
    )
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Missing optional app dependencies." in captured.err
