"""Unified Gradio interface for DistilBART summarization and optional BERT-NER."""

from __future__ import annotations

from typing import Any

from text_summarizer.engine import SummarizerEngine

EXAMPLE_ARTICLES = [
    [
        "Artificial intelligence has evolved rapidly over the past decade, transforming "
        "healthcare, software engineering, and scientific research. Modern transformer "
        "architectures allow compact distilled models such as DistilBART to generate "
        "fluent summaries on consumer hardware while preserving key facts and entities. "
        "Researchers at universities and labs across the United States and Europe continue "
        "to benchmark smaller, faster models that lower inference latency and energy use.",
        30,
        100,
        True,
    ],
    [
        "Renewable energy deployment reached record levels globally this year as solar and "
        "wind costs continued to fall. Grid operators are pairing utility-scale batteries "
        "with smart forecasting systems to smooth out intermittent generation during peak "
        "evening demand. Policymakers emphasize that upgrading high-voltage transmission "
        "lines remains essential to connect remote solar farms to urban load centers.",
        25,
        90,
        False,
    ],
]

ENTITY_COLOR_MAP = {
    "PER": "#3b82f6",
    "ORG": "#10b981",
    "LOC": "#f59e0b",
    "MISC": "#8b5cf6",
}


def build_interface(engine: SummarizerEngine) -> Any:
    """Build and return the unified Gradio Blocks application."""
    try:
        import gradio as gr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The 'gradio' package is required to launch the web UI. "
            "Install runtime dependencies with: uv pip install -e '.[app]'"
        ) from exc

    def run_pipeline(
        text: str,
        min_length: int,
        max_length: int,
        include_ner: bool,
    ) -> tuple[str, list[tuple[str, str | None]], str]:
        try:
            result = engine.summarize(
                text,
                min_length=int(min_length),
                max_length=int(max_length),
                include_ner=bool(include_ner),
            )
        except ValueError as err:
            return f"Validation error: {err}", [], "Status: Validation failed"
        except Exception as err:  # pragma: no cover - runtime safety net in UI
            return f"Inference error: {err}", [], "Status: Inference failed"

        reduction_pct = max(0.0, (1.0 - result.compression_ratio) * 100.0)
        stats = (
            f"Device: {result.device.upper()} | "
            f"Input: {result.input_words} words | "
            f"Summary: {result.summary_words} words | "
            f"Reduction: {reduction_pct:.1f}% | "
            f"Chunks: {result.chunks_processed}"
        )
        return result.summary, result.entities, stats

    with gr.Blocks(title="DistilBART Text Summarizer + BERT-NER") as demo:
        gr.Markdown(
            "# DistilBART Text Summarizer\n"
            "Summarize long-form text with `sshleifer/distilbart-cnn-12-6` and optionally "
            "highlight named entities using `dslim/bert-base-NER`."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="Input Text",
                    placeholder="Paste an article or paragraph (at least 50 characters)...",
                    lines=12,
                )
                with gr.Row():
                    min_slider = gr.Slider(
                        minimum=10,
                        maximum=max(150, engine.config.default_min_length),
                        value=engine.config.default_min_length,
                        step=5,
                        label="Min Summary Length",
                    )
                    max_slider = gr.Slider(
                        minimum=30,
                        maximum=max(300, engine.config.default_max_length),
                        value=engine.config.default_max_length,
                        step=10,
                        label="Max Summary Length",
                    )
                ner_toggle = gr.Checkbox(
                    label="Highlight Named Entities (BERT-NER)",
                    value=False,
                )
                submit_btn = gr.Button("Summarize", variant="primary")

            with gr.Column(scale=1):
                summary_output = gr.Textbox(label="Summary", lines=8, interactive=False)
                ner_output = gr.HighlightedText(
                    label="Named Entities (when enabled)",
                    color_map=ENTITY_COLOR_MAP,
                    combine_adjacent=False,
                )
                stats_output = gr.Markdown(
                    value=f"Device: {engine.device.upper()} (models load lazily on first run)"
                )

        gr.Examples(
            examples=EXAMPLE_ARTICLES,
            inputs=[input_text, min_slider, max_slider, ner_toggle],
        )

        submit_btn.click(
            fn=run_pipeline,
            inputs=[input_text, min_slider, max_slider, ner_toggle],
            outputs=[summary_output, ner_output, stats_output],
        )

    return demo
