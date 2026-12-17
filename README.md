# DistilBART Text Summarizer + BERT-NER

A lightweight, modular Python application for abstractive text summarization using `sshleifer/distilbart-cnn-12-6`, paired with optional Named Entity Recognition (NER) highlighting via `dslim/bert-base-NER`.

## Key Features

- **Unified Gradio UI & CLI**: Run either the interactive web app (`python app.py` / `text-summarizer`) or headless CLI summarization (`text-summarizer --text "..."`).
- **Lazy Model Loading & Auto Device Detection**: Models load on first inference instead of import time, automatically selecting `cuda`, `mps`, or `cpu`.
- **Safe Input Validation & Long-Text Chunking**: Trims input before enforcing minimum length, validates `min_length < max_length`, passes `truncation=True`, and splits long articles into sentence-aware chunks to avoid DistilBART's 1,024-token ceiling.
- **Lossless NER Span Stitching**: Sorts entity spans and skips overlapping ranges so Gradio `HighlightedText` output always reconstructs the summary text verbatim.

## Demo

### Summarization View
![Text Summarizer Demo](demo.png)

### Summarization + BERT-NER View
![Text Summarizer with NER Demo](docs/demo-ner.png)

## Installation

Requires Python 3.10+. Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
uv venv
uv pip install -e ".[app]"
```

For local development and testing (CPU-only, no PyTorch/Gradio download required):

```bash
uv venv
uv pip install -e ".[dev]"
```

## Usage

### Launch the Gradio Web App

```bash
python app.py
# or via the installed console script:
text-summarizer --host 127.0.0.1 --port 7860
```

### Headless CLI Summarization

```bash
text-summarizer \
  --text "Paste your article here (at least 50 characters)..." \
  --min-length 30 \
  --max-length 120 \
  --ner
```

Run `text-summarizer --help` to see all options (`--model-id`, `--ner-model-id`, `--device`, `--share`, etc.).

## Project Structure

```text
├── app.py                        # Thin root launcher (python app.py)
├── pyproject.toml                # Packaging, [app]/[dev] extras, Ruff & pytest config
├── demo.png                      # Summarizer UI screenshot
├── docs/demo-ner.png             # Summarizer + NER screenshot
├── src/text_summarizer/
│   ├── config.py                 # SummarizerConfig & CUDA/MPS/CPU device detection
│   ├── formatting.py             # Validation, chunking, lossless NER span stitching
│   ├── engine.py                 # Lazy SummarizerEngine & SummaryResult
│   ├── ui.py                     # Unified Gradio Blocks UI
│   └── cli.py                    # CLI entrypoint
└── tests/                        # Fast CPU-only pytest suite
```

## Development & Quality Checks

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
