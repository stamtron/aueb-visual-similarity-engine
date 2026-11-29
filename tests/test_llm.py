"""The Gemini step, with a fake client: no network, no key, no cost."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")

from vsim import llm
from vsim.clustering import load_dataset, preprocess
from vsim.search import build_index, search


class FakeClient:
    """Records each request and answers with canned JSON."""

    def __init__(self, answer):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)
        self._answer = answer

    def _generate(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        return SimpleNamespace(text=json.dumps(self._answer(len(self.calls))))


def _images(contents):
    return [p for p in contents if not isinstance(p, str)]


def test_label_clusters_sends_typical_members_and_saves(dataset, monkeypatch):
    ds = preprocess(dataset, k=3)
    fake = FakeClient(lambda n: {"name": f"group {n}", "attributes": ["red"],
                                 "confidence": "high"})
    monkeypatch.setattr(llm, "_client", lambda: fake)

    out = llm.label_clusters(ds, n_per_cluster=4)

    data = load_dataset(ds)
    assert len(fake.calls) == 3 == len(out)
    for row, call in zip(out, fake.calls):
        assert len(_images(call.contents)) == len(row["sample_ids"]) <= 4
        members = {str(i) for i in data["ids"][data["assign"] == row["cluster"]]}
        assert set(row["sample_ids"]) <= members  # only images from that cluster
        assert call.config.response_mime_type == "application/json"
    saved = json.loads((data["dir"] / "llm_labels.json").read_text())
    assert [c["llm_name"] for c in saved["clusters"]] == ["group 1", "group 2", "group 3"]
    assert (data["dir"] / "clusters.npz").is_file()  # the CLIP labels are untouched


def test_explain_results_keeps_result_order(dataset, tmp_path, monkeypatch):
    idx = build_index(dataset, tmp_path / "i.npz")
    results = search(str(dataset / "1.jpg"), 3, idx)
    # the model may answer out of order or skip one; we map by result number
    fake = FakeClient(lambda n: {"explanations": [{"result": 3, "text": "c"},
                                                  {"result": 1, "text": "a"}]})
    monkeypatch.setattr(llm, "_client", lambda: fake)

    notes = llm.explain_results(str(dataset / "1.jpg"), results, idx)

    assert notes == ["a", "(no explanation returned)", "c"]
    assert len(_images(fake.calls[0].contents)) == 4  # the query plus 3 results, one request


def test_missing_key_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env up here
    monkeypatch.setattr("dotenv.find_dotenv", lambda **kw: "")
    with pytest.raises(llm.LLMUnavailable, match="GEMINI_API_KEY"):
        llm._client()
