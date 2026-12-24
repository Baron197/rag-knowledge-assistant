"""Regression tests for robustness: awkward documents, failed or repeated ingests,
non-ASCII API keys, and the UI's text and slider helpers. All keyless and offline."""
from __future__ import annotations

import importlib
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.rag import ingest as ingest_module
from src.rag.chunking import _ntokens, chunk_text
from src.rag.config import Settings
from src.rag.embeddings import FakeEmbedder
from src.rag.ingest import ingest
from src.rag.vectorstore import NumpyVectorStore

ROOT = Path(__file__).resolve().parents[1]


def _settings(tmp_path) -> Settings:
    """Keyless settings over a one-document temp corpus."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Alpha document about API keys.", encoding="utf-8")
    return Settings(llm_provider="fake", embedding_provider="fake", vector_backend="numpy",
                    docs_dir=docs, index_dir=tmp_path / "index", trace_dir=tmp_path / "traces")


def test_special_token_text_is_ordinary_text():
    """A document that mentions a tokenizer control token can still be chunked."""
    assert chunk_text("The <|endoftext|> marker ends a document.")[0].text.count("<|endoftext|>") == 1


@pytest.mark.parametrize("text", [
    "\u6c38" * 5000,                                                 # no spaces at all
    " ".join(["w" * 700] * 30),                                      # very long words
    ". ".join(" ".join(["token"] * n) for n in (100, 790, 100, 790)),  # overlap + big segment
])
def test_no_chunk_exceeds_the_budget(text):
    """Every chunk stays within chunk_size, and no text is dropped."""
    chunks = chunk_text(text, chunk_size=800, overlap=120)
    assert max(_ntokens(c.text) for c in chunks) <= 800
    assert sum(len(c.text) for c in chunks) >= len(text) * 0.99


def test_reingest_without_reset_updates_instead_of_duplicating(tmp_path):
    """Ingesting twice without a reset keeps one copy of each chunk, with the new text."""
    s = _settings(tmp_path)
    ingest(s, reset=True)
    (s.docs_dir / "a.md").write_text("Changed text.", encoding="utf-8")
    ingest(s, reset=False)
    docs = NumpyVectorStore(s.index_dir).all_docs()
    assert [d.text for d in docs] == ["Changed text."]


def test_failed_ingest_keeps_the_previous_index(tmp_path, monkeypatch):
    """If embedding fails, the index that was being replaced is still there."""
    s = _settings(tmp_path)
    ingest(s, reset=True)

    class BrokenEmbedder(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("embedding API is down")

    monkeypatch.setattr(ingest_module, "get_embedder", lambda settings: BrokenEmbedder())
    with pytest.raises(RuntimeError):
        ingest(s, reset=True)
    assert NumpyVectorStore(s.index_dir).count() == 1


def test_non_ascii_api_key_is_handled(tmp_path, monkeypatch):
    """A wrong non-ASCII key is a 401 (not a 500), and a right one is accepted."""
    for key, value in {"DOCS_DIR": "data/docs", "INDEX_DIR": str(tmp_path / "index"),
                       "TRACE_DIR": str(tmp_path / "traces"), "LLM_PROVIDER": "fake",
                       "EMBEDDING_PROVIDER": "fake", "VECTOR_BACKEND": "numpy",
                       "API_KEY": "kunci-\u00e9"}.items():
        monkeypatch.setenv(key, value)
    from src.rag import api
    importlib.reload(api)
    client = TestClient(api.app)
    body = {"question": "What are the rate limits?"}
    assert client.post("/query", json=body, headers={"X-API-Key": b"\xe9"}).status_code == 401
    right = {"X-API-Key": "kunci-\u00e9".encode()}
    assert client.post("/query", json=body, headers=right).status_code == 200


def _ui_common(monkeypatch):
    """Import ui/common.py the way Streamlit does (ui/ on sys.path)."""
    monkeypatch.syspath_prepend(str(ROOT / "ui"))
    import common
    return common


def test_answer_html_keeps_prices_and_code_and_blocks_html(monkeypatch):
    """`$` must not start a LaTeX formula, code must not show entities, HTML is inert."""
    common = _ui_common(monkeypatch)
    out = common.answer_html("Free $0, Growth $49 [1]. Send `Bearer <key>`. <img src=x onerror=y>",
                             [{"n": 1}])
    assert "$" not in out and "&#36;0" in out and "&#36;49" in out
    assert "<code>Bearer &lt;key&gt;</code>" in out
    assert '<span class="cite">[1]</span>' in out
    assert "<img" not in out
    # Markup inside code stays escaped too.
    assert "<b>" not in common.answer_html("`<b>x</b>` and ```\n<b>y</b>\n```", [])


def test_escape_math_leaves_code_alone(monkeypatch):
    """Dollar signs are escaped in prose and untouched in code."""
    common = _ui_common(monkeypatch)
    assert common.escape_math("$0 or `$HOME` or $49") == "\\$0 or `$HOME` or \\$49"


def test_k_slider_keeps_every_change(monkeypatch):
    """Each move of the k slider sticks (every second one used to snap back)."""
    from streamlit.testing.v1 import AppTest

    common = _ui_common(monkeypatch)
    monkeypatch.setattr(common, "APP_PASSWORD", "")
    monkeypatch.setattr(common, "get_health", lambda: None)
    monkeypatch.setattr(common, "get_metrics", lambda: {})
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "chat.py"), default_timeout=60).run()
    for value in (8, 12, 3):
        at.slider[0].set_value(value).run()
        assert at.session_state.k == value


def test_analytics_shows_every_query_without_a_filter(monkeypatch):
    """The time slider has microseconds, traces are finer: no row may fall off the end."""
    import requests
    from streamlit.testing.v1 import AppTest

    rows = [{"ts": 1793212345.1234567 + i * 60.0000007, "question": f"q{i}",
             "timings_ms": {"retrieval": 1.0 + i, "generation": 2.0},
             "cost_usd": 0.0002 + i * 0.0000317} for i in range(5)]

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"queries": rows}

    common = _ui_common(monkeypatch)
    monkeypatch.setattr(common, "APP_PASSWORD", "")
    monkeypatch.setattr(common, "get_health", lambda: {"status": "ok"})
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply())
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "analytics.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Showing **5** of 5" in c.value for c in at.caption)
    # The 4-minute span can be narrowed: a 15-minute step would only allow all or nothing.
    time_slider = at.slider[0]
    assert time_slider.label == "Time range" and time_slider.step == 1_000_000  # 1 s
    lo, hi = time_slider.value
    time_slider.set_value((lo, hi - timedelta(seconds=30))).run()
    assert any("Showing **4** of 5" in c.value for c in at.caption)
    # Costs are far below a cent, so that slider needs a much finer step than 0.01.
    at.slider[0].set_value((lo, hi)).run()
    cost = next(s for s in at.slider if s.label == "Cost (USD)")
    cost.set_value((cost.value[0], 0.00025)).run()
    assert any("Showing **2** of 5" in c.value for c in at.caption)


def test_openai_temperature_only_with_reasoning_off():
    """GPT-6 answers 400 to temperature=0 while reasoning; older models get no effort."""
    from src.rag.llm import openai_options

    def options(effort):
        return openai_options(Settings(openai_reasoning_effort=effort))

    assert options("none") == {"reasoning_effort": "none", "temperature": 0}
    assert options("low") == {"reasoning_effort": "low"}
    assert options("") == {"temperature": 0}
