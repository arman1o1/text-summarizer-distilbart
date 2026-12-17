"""Unit tests for the Gradio UI wiring with a stubbed gradio module."""

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from text_summarizer.config import SummarizerConfig
from text_summarizer.engine import SummarizerEngine
from text_summarizer.ui import build_interface


class _DummyContext:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def __enter__(self) -> "_DummyContext":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class _DummyComponent:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs
        self.click_handler: Any = None

    def click(self, *, fn: Any, inputs: Any, outputs: Any) -> None:
        self.click_handler = fn


def test_build_interface_and_run_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    components: list[_DummyComponent] = []

    def make_component(*args: Any, **kwargs: Any) -> _DummyComponent:
        comp = _DummyComponent(*args, **kwargs)
        components.append(comp)
        return comp

    fake_gradio = SimpleNamespace(
        Blocks=lambda **kw: _DummyContext(**kw),
        Row=lambda **kw: _DummyContext(**kw),
        Column=lambda **kw: _DummyContext(**kw),
        Markdown=make_component,
        Textbox=make_component,
        Slider=make_component,
        Checkbox=make_component,
        Button=make_component,
        HighlightedText=make_component,
        Examples=make_component,
    )
    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)

    engine = SummarizerEngine(
        SummarizerConfig(device="cpu", min_input_chars=20),
        summarizer_fn=lambda text, **kw: [{"summary_text": "Concise UI summary."}],
        ner_fn=lambda text: [{"start": 0, "end": 7, "entity_group": "MISC"}],
    )
    build_interface(engine)

    submit_btn = next(c for c in components if c.args == ("Summarize",))
    summary, entities, stats = submit_btn.click_handler(
        "This input article is definitely long enough for validation.",
        15,
        60,
        True,
    )
    assert summary == "Concise UI summary."
    assert entities[0] == ("Concise", "MISC")
    assert "Device: CPU" in stats

    err_summary, err_entities, err_status = submit_btn.click_handler("too short", 15, 60, False)
    assert err_summary.startswith("Validation error:")
    assert err_entities == []
    assert err_status == "Status: Validation failed"
