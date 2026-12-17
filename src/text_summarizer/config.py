"""Configuration and device detection for the text summarizer."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"
DEFAULT_NER_MODEL = "dslim/bert-base-NER"


def detect_device(requested: str | None = None) -> str:
    """Resolve execution device ('cuda', 'mps', or 'cpu').

    When ``requested`` is None or ``"auto"``, automatically detects CUDA or MPS
    if PyTorch is installed, falling back to ``"cpu"``.
    """
    if requested and requested.lower() != "auto":
        normalized = requested.lower()
        if normalized not in {"cpu", "cuda", "mps"}:
            raise ValueError(
                f"Unsupported device '{requested}'. Expected one of: auto, cpu, cuda, mps."
            )
        return normalized

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def device_to_pipeline_arg(device: str) -> int | str:
    """Convert a device string into the value expected by ``transformers.pipeline``."""
    if device == "cuda":
        return 0
    if device == "mps":
        return "mps"
    return -1


@dataclass(frozen=True)
class SummarizerConfig:
    """Runtime settings for DistilBART summarization and optional BERT-NER."""

    model_id: str = DEFAULT_SUMMARIZER_MODEL
    ner_model_id: str = DEFAULT_NER_MODEL
    min_input_chars: int = 50
    max_chunk_words: int = 700
    default_min_length: int = 30
    default_max_length: int = 130
    device: str = "auto"

    def resolved_device(self) -> str:
        """Return the concrete execution device ('cuda', 'mps', or 'cpu')."""
        return detect_device(self.device)
