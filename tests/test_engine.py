"""Unit tests for SummarizerEngine lazy loading, chunking, and NER orchestration."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from text_summarizer.config import SummarizerConfig, detect_device
from text_summarizer.engine import (
    SummarizerEngine,
    _resolve_max_input_tokens,
    split_chunks_to_token_budget,
)


def test_detect_device_validates_explicit_choice() -> None:
    assert detect_device("cpu") == "cpu"
    assert detect_device("CUDA") == "cuda"
    with pytest.raises(ValueError, match="Unsupported device"):
        detect_device("tpu")


def test_engine_does_not_load_models_at_init() -> None:
    engine = SummarizerEngine(SummarizerConfig(device="cpu"))
    assert engine._summarizer_fn is None
    assert engine._ner_fn is None
    assert engine.device == "cpu"


def test_engine_single_chunk_passes_truncation_and_scales_short_chunk_bounds() -> None:
    calls: list[dict[str, Any]] = []
    ner_called = False

    def fake_summarizer(text: str, **kwargs: Any) -> list[dict[str, str]]:
        calls.append({"text": text, **kwargs})
        return [{"summary_text": "Google released Gemini in California."}]

    def fake_ner(text: str) -> list[dict[str, Any]]:
        nonlocal ner_called
        ner_called = True
        return []

    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20),
        summarizer_fn=fake_summarizer,
        ner_fn=fake_ner,
    )
    article = "Google announced a major update to Gemini at its California headquarters today."
    result = engine.summarize(article, min_length=15, max_length=60, include_ner=False)

    assert result.summary == "Google released Gemini in California."
    assert result.chunks_processed == 1
    assert result.entities == []
    assert not ner_called
    assert len(calls) == 1
    assert calls[0]["truncation"] is True
    assert calls[0]["do_sample"] is False
    assert calls[0]["max_length"] == 12
    assert calls[0]["min_length"] == 6


def test_engine_runs_ner_and_multi_chunk_summarization() -> None:
    def fake_summarizer(text: str, **kwargs: Any) -> list[dict[str, str]]:
        first_word = text.split()[0]
        return [{"summary_text": f"Summary of {first_word}."}]

    def fake_ner(text: str) -> list[dict[str, Any]]:
        return [{"start": 11, "end": 17, "entity_group": "MISC"}]

    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20, max_chunk_words=10),
        summarizer_fn=fake_summarizer,
        ner_fn=fake_ner,
    )
    long_text = (
        "Alpha1 sentence has several words in it right now. "
        "Beta22 sentence also has several words in it right now."
    )
    result = engine.summarize(long_text, min_length=10, max_length=40, include_ner=True)

    assert result.chunks_processed == 2
    assert result.summary == "Summary of Alpha1. Summary of Beta22."
    assert "".join(seg for seg, _ in result.entities) == result.summary
    assert any(label == "MISC" for _, label in result.entities)


def test_split_chunks_to_token_budget_splits_dense_chunks() -> None:
    class FakeTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            tokens = text.split()
            return list(range(len(tokens) * 2))

        def decode(
            self,
            token_ids: list[int],
            *,
            skip_special_tokens: bool = True,
            clean_up_tokenization_spaces: bool = True,
        ) -> str:
            return " ".join(f"tok{i}" for i in token_ids)

    chunks = ["short chunk", "one two three four five"]
    bounded = split_chunks_to_token_budget(chunks, FakeTokenizer(), max_tokens=4)
    assert bounded[0] == "short chunk"
    assert len(bounded) == 4


def test_resolve_max_input_tokens_ignores_sentinel_model_max_length() -> None:
    tok = SimpleNamespace(model_max_length=10**30)
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1024))
    assert _resolve_max_input_tokens(tok, model) == 1024


def test_engine_get_summarizer_uses_seq2seq_automodel(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTensor:
        def to(self, device: Any) -> "FakeTensor":
            return self

    class FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class FakeModel:
        config = SimpleNamespace(max_position_embeddings=1024)

        def to(self, device: Any) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def generate(self, **kwargs: Any) -> list[list[int]]:
            assert kwargs["min_length"] == 10
            assert kwargs["max_length"] == 20
            assert kwargs["do_sample"] is False
            return [[1, 2, 3]]

    class FakeTokenizer:
        model_max_length = 1024

        def __call__(self, text: str, **kwargs: Any) -> dict[str, FakeTensor]:
            assert kwargs["truncation"] is True
            assert kwargs["max_length"] == 1024
            return {"input_ids": FakeTensor()}

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3]

        def decode(self, ids: Any, **kwargs: Any) -> str:
            return "Synthetic seq2seq summary."

    fake_torch = SimpleNamespace(
        device=lambda name: f"dev:{name}",
        inference_mode=lambda: FakeNoGrad(),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda mid: FakeTokenizer()),
        AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda mid: FakeModel()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    engine = SummarizerEngine(SummarizerConfig(device="cpu", min_input_chars=10))
    article = "This article contains twenty-five words " + " ".join(f"w{i}" for i in range(20))
    res = engine.summarize(article, min_length=10, max_length=20)
    assert res.summary == "Synthetic seq2seq summary."
