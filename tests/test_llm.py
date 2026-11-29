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
        self.interactions = SimpleNamespace(create=self._create)
        self._answer = answer

    def _create(self, **kwargs):
        self.calls.append(SimpleNamespace(**kwargs))
        return SimpleNamespace(output_text=json.dumps(self._answer(len(self.calls))))


def _images(parts):
    return [p for p in parts if p["type"] == "image"]


def test_label_clusters_sends_typical_members_and_saves(dataset, monkeypatch):
    ds = preprocess(dataset, k=3)
    fake = FakeClient(lambda n: {"name": f"group {n}", "attributes": ["red"],
                                 "confidence": "high"})
    monkeypatch.setattr(llm, "_client", lambda: fake)

    out = llm.label_clusters(ds, n_per_cluster=4)

    data = load_dataset(ds)
    assert len(fake.calls) == 3 == len(out)
    for row, call in zip(out, fake.calls):
        assert len(_images(call.input)) == len(row["sample_ids"]) <= 4
        members = {str(i) for i in data["ids"][data["assign"] == row["cluster"]]}
        assert set(row["sample_ids"]) <= members  # only images from that cluster
        assert call.response_format["mime_type"] == "application/json"
        assert call.timeout == llm.TIMEOUT_S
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
    assert len(_images(fake.calls[0].input)) == 4  # the query plus 3 results, one request


def test_missing_key_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env up here
    monkeypatch.setattr("dotenv.find_dotenv", lambda **kw: "")
    with pytest.raises(llm.LLMUnavailable, match="GEMINI_API_KEY"):
        llm._client()


def test_client_has_a_timeout_and_few_retries(monkeypatch):
    """The SDK default (no timeout, 5 retries with backoff) looks like a hang to students."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    http = llm._client()._api_client._http_options
    assert http.timeout == llm.TIMEOUT_S * 1000
    assert http.retry_options.attempts == llm.ATTEMPTS


def test_failed_call_is_a_clear_error(monkeypatch):
    def boom(**kwargs):
        raise TimeoutError("read timed out")

    client = SimpleNamespace(interactions=SimpleNamespace(create=boom))
    with pytest.raises(llm.LLMUnavailable, match="TimeoutError"):
        llm._ask_json(client, "gemini-test", ["hi"], llm.CLUSTER_SCHEMA)


def test_label_clusters_falls_back_to_clip_and_stops_asking(dataset, monkeypatch, capsys):
    """Gemini works for cluster 0, then times out: the rest get CLIP labels, no more waiting."""
    def answer(n):
        if n > 1:
            raise TimeoutError("read timed out")
        return {"name": "reds", "attributes": ["red"], "confidence": "high"}

    fake = FakeClient(answer)
    monkeypatch.setattr(llm, "_client", lambda: fake)
    ds = preprocess(dataset, k=3)

    out = llm.label_clusters(ds, n_per_cluster=2)

    clip = [str(x) for x in load_dataset(ds)["labels"]]
    assert len(fake.calls) == 2  # stopped after the first failure
    assert [r["source"] for r in out] == ["gemini", "clip", "clip"]
    assert out[0]["llm_name"] == "reds"
    assert [r["llm_name"] for r in out[1:]] == clip[1:]
    assert "using the CLIP labels" in capsys.readouterr().err


def test_label_clusters_without_a_key_uses_clip(dataset, monkeypatch):
    def no_key():
        raise llm.LLMUnavailable("No GEMINI_API_KEY")

    monkeypatch.setattr(llm, "_client", no_key)
    ds = preprocess(dataset, k=3)
    out = llm.label_clusters(ds)
    assert [r["llm_name"] for r in out] == [str(x) for x in load_dataset(ds)["labels"]]
    assert {r["source"] for r in out} == {"clip"}


def test_explain_results_falls_back_to_clip(dataset, tmp_path, monkeypatch, capsys):
    idx = build_index(dataset, tmp_path / "i.npz")
    results = search(str(dataset / "1.jpg"), 3, idx)

    def busy(**kwargs):
        raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(llm, "_client",
                        lambda: SimpleNamespace(interactions=SimpleNamespace(create=busy)))
    notes = llm.explain_results(str(dataset / "1.jpg"), results, idx)
    assert notes == [r.explanation for r in results]
    assert "CLIP explanations" in capsys.readouterr().err


def test_cli_search_llm_still_prints_results_when_gemini_fails(dataset, tmp_path, monkeypatch,
                                                                capsys):
    from vsim.cli import main

    idx = build_index(dataset, tmp_path / "i.npz")
    monkeypatch.setattr(llm, "_client", lambda: (_ for _ in ()).throw(llm.LLMUnavailable("x")))
    assert main(["search", str(dataset / "1.jpg"), "-k", "3", "--index", str(idx), "--llm"]) == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 3 and "gemini:" not in out


def test_available_models_lists_gemini_models(monkeypatch):
    models = [SimpleNamespace(name="models/gemini-x-flash"),
              SimpleNamespace(name="models/text-embedding-9")]
    fake = SimpleNamespace(models=SimpleNamespace(list=lambda: iter(models)))
    monkeypatch.setattr(llm, "_client", lambda: fake)
    assert llm.available_models() == ["gemini-x-flash"]


def test_request_shape_for_the_interactions_api(dataset, monkeypatch):
    """Text and images go in order as typed parts; the reply is constrained by a JSON schema."""
    ds = preprocess(dataset, k=3)
    fake = FakeClient(lambda n: {"name": "x", "attributes": [], "confidence": "low"})
    monkeypatch.setattr(llm, "_client", lambda: fake)
    llm.label_clusters(ds, n_per_cluster=2, model="gemini-test")
    call = fake.calls[0]
    assert call.model == "gemini-test"
    assert call.input[0]["type"] == "text"
    assert {p["mime_type"] for p in _images(call.input)} == {"image/jpeg"}
    assert call.response_format == {"type": "text", "mime_type": "application/json",
                                    "schema": llm.CLUSTER_SCHEMA}
