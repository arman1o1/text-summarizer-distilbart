"""Lazy-loading DistilBART summarization and optional BERT-NER engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from text_summarizer.config import SummarizerConfig, device_to_pipeline_arg
from text_summarizer.formatting import (
    chunk_text,
    format_ner_spans,
    validate_length_bounds,
    validate_text,
)

SummarizerPipeline = Callable[..., list[Mapping[str, Any]]]
NerPipeline = Callable[[str], Sequence[Mapping[str, Any]]]

_DEFAULT_MAX_INPUT_TOKENS = 1024
_MAX_REASONABLE_TOKEN_LIMIT = 1_000_000


class TokenizerLike(Protocol):
    """Minimal tokenizer interface used for token-budget chunking."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str: ...


def _resolve_max_input_tokens(tokenizer: Any, model: Any) -> int:
    """Resolve safe encoder token limit from model config and tokenizer."""
    candidates: list[int] = []
    model_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if isinstance(model_limit, int) and 0 < model_limit < _MAX_REASONABLE_TOKEN_LIMIT:
        candidates.append(model_limit)
    tok_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_limit, int) and 0 < tok_limit < _MAX_REASONABLE_TOKEN_LIMIT:
        candidates.append(tok_limit)
    return min(candidates) if candidates else _DEFAULT_MAX_INPUT_TOKENS


def split_chunks_to_token_budget(
    chunks: Sequence[str],
    tokenizer: TokenizerLike,
    max_tokens: int,
) -> list[str]:
    """Ensure every chunk fits within ``max_tokens`` BPE tokens without silent truncation."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive (got {max_tokens}).")

    bounded: list[str] = []
    for chunk in chunks:
        token_ids = tokenizer.encode(chunk, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            bounded.append(chunk)
            continue
        for idx in range(0, len(token_ids), max_tokens):
            piece = tokenizer.decode(
                token_ids[idx : idx + max_tokens],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            if piece:
                bounded.append(piece)
    return bounded


@dataclass(frozen=True)
class SummaryResult:
    """Structured output returned by ``SummarizerEngine.summarize``."""

    summary: str
    input_words: int
    summary_words: int
    compression_ratio: float
    chunks_processed: int
    device: str
    entities: list[tuple[str, str | None]] = field(default_factory=list)


class SummarizerEngine:
    """Orchestrates lazy model initialization, chunked summarization, and optional NER."""

    def __init__(
        self,
        config: SummarizerConfig | None = None,
        *,
        summarizer_fn: SummarizerPipeline | None = None,
        ner_fn: NerPipeline | None = None,
        tokenizer: TokenizerLike | None = None,
        max_input_tokens: int = _DEFAULT_MAX_INPUT_TOKENS,
    ) -> None:
        self.config = config or SummarizerConfig()
        self._device: str | None = None
        self._summarizer_fn: SummarizerPipeline | None = summarizer_fn
        self._ner_fn: NerPipeline | None = ner_fn
        self._tokenizer: TokenizerLike | None = tokenizer
        self._max_input_tokens = max_input_tokens

    @property
    def device(self) -> str:
        """Resolved execution device ('cuda', 'mps', or 'cpu')."""
        if self._device is None:
            self._device = self.config.resolved_device()
        return self._device

    def _get_summarizer(self) -> SummarizerPipeline:
        if self._summarizer_fn is None:
            try:
                import torch  # type: ignore[import-not-found]
                from transformers import (  # type: ignore[import-not-found]
                    AutoModelForSeq2SeqLM,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "The 'transformers' and 'torch' packages are required for model inference. "
                    "Install runtime dependencies with: uv pip install -e '.[app]'"
                ) from exc

            # Use AutoModelForSeq2SeqLM directly; Transformers v5 removed pipeline("summarization").
            tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_id)
            target_device = torch.device(self.device)
            model.to(target_device)
            model.eval()

            max_input_tokens = _resolve_max_input_tokens(tokenizer, model)
            self._tokenizer = tokenizer
            self._max_input_tokens = max_input_tokens

            def _run_summarizer(
                text: str,
                *,
                min_length: int = 30,
                max_length: int = 130,
                do_sample: bool = False,
                truncation: bool = True,
            ) -> list[dict[str, str]]:
                tokenize_kwargs: dict[str, Any] = {
                    "return_tensors": "pt",
                    "truncation": truncation,
                }
                if truncation:
                    tokenize_kwargs["max_length"] = max_input_tokens
                encoded = tokenizer(text, **tokenize_kwargs)
                encoded = {key: tensor.to(target_device) for key, tensor in encoded.items()}
                with torch.inference_mode():
                    output_ids = model.generate(
                        **encoded,
                        min_length=min_length,
                        max_length=max_length,
                        do_sample=do_sample,
                    )
                summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
                return [{"summary_text": summary}]

            self._summarizer_fn = _run_summarizer
        return self._summarizer_fn

    def _get_ner(self) -> NerPipeline:
        if self._ner_fn is None:
            try:
                from transformers import pipeline  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "The 'transformers' package is required for NER inference. "
                    "Install runtime dependencies with: uv pip install -e '.[app]'"
                ) from exc

            self._ner_fn = pipeline(
                "ner",
                model=self.config.ner_model_id,
                aggregation_strategy="simple",
                stride=64,
                device=device_to_pipeline_arg(self.device),
            )
        return self._ner_fn

    def _summarize_chunk(
        self,
        summarizer: SummarizerPipeline,
        chunk: str,
        min_length: int,
        max_length: int,
    ) -> str:
        chunk_word_count = len(chunk.split())
        effective_max = max(2, min(max_length, max(chunk_word_count, 10)))
        if effective_max <= min_length:
            effective_min = max(1, min(effective_max - 1, effective_max // 2))
        else:
            effective_min = min_length
        output = summarizer(
            chunk,
            min_length=effective_min,
            max_length=effective_max,
            do_sample=False,
            truncation=True,
        )
        if not output or "summary_text" not in output[0]:
            raise RuntimeError("Summarization pipeline returned an empty or malformed response.")
        return str(output[0]["summary_text"]).strip()

    def summarize(
        self,
        text: str,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        include_ner: bool = False,
    ) -> SummaryResult:
        """Validate, chunk, summarize, and optionally run NER on the summary."""
        cleaned = validate_text(text, min_chars=self.config.min_input_chars)
        resolved_min = self.config.default_min_length if min_length is None else min_length
        resolved_max = self.config.default_max_length if max_length is None else max_length
        min_val, max_val = validate_length_bounds(resolved_min, resolved_max)

        summarizer = self._get_summarizer()
        chunks = chunk_text(cleaned, max_words=self.config.max_chunk_words)
        if self._tokenizer is not None:
            # Reserve two slots for BOS/EOS special tokens when splitting dense chunks.
            token_budget = max(16, self._max_input_tokens - 2)
            chunks = split_chunks_to_token_budget(chunks, self._tokenizer, token_budget)

        partial_summaries = [
            self._summarize_chunk(summarizer, chunk, min_val, max_val) for chunk in chunks
        ]
        summary_text = " ".join(part for part in partial_summaries if part).strip()

        entities: list[tuple[str, str | None]] = []
        if include_ner and summary_text:
            ner_pipeline = self._get_ner()
            raw_entities = ner_pipeline(summary_text)
            entities = format_ner_spans(summary_text, raw_entities)

        input_words = len(cleaned.split())
        summary_words = len(summary_text.split())
        compression_ratio = round(summary_words / input_words, 3) if input_words else 0.0

        return SummaryResult(
            summary=summary_text,
            input_words=input_words,
            summary_words=summary_words,
            compression_ratio=compression_ratio,
            chunks_processed=len(chunks),
            device=self.device,
            entities=entities,
        )
