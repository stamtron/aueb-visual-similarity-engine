"""Optional: ask a vision-language model (Google Gemini) to name clusters and explain results.

This is "the LLM version" from deck 2, next to the CLIP-tag version the engine uses by default:

* `label_clusters(dataset_id)` sends a few typical images from each cluster and asks for a
  short name plus shared attributes, as JSON. Open vocabulary: it can name things the fixed
  CLIP tag list has no word for.
* `explain_results(query, results, index_path)` sends the query and its top-K results in
  one request and asks, for each result, what it visibly shares with the query.

Why it is optional and kept apart from the core:

* it needs a network connection, an API key, and costs money per image;
* it is slower (seconds, not microseconds) and can be confidently wrong;
* so it never replaces the stored CLIP labels. Cluster names go to `llm_labels.json` next to
  the dataset, and `clusters.npz` and `assign` are untouched;
* and it is never required. If Gemini is slow, busy, rate-limited or not set up, both functions
  fall back to the CLIP label or explanation the engine already has, say so on stderr, and
  mark each answer with its `source` ("gemini" or "clip"). A demo should not die on a 503.

Setup: `uv sync --extra llm`, then copy `.env.example` to `.env` and paste a key from
Google AI Studio. The key is read from `GEMINI_API_KEY` (environment or `.env`); the model
from `GEMINI_MODEL`, default `DEFAULT_MODEL`. Requests use Google's Interactions API
(`client.interactions.create`), the one AI Studio recommends for new code. Images go through `images.load_image` like
everything else, then are downscaled: the model does not need full resolution and smaller
uploads are faster and cheaper.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

from .clustering import load_dataset
from .images import list_images, load_image

DEFAULT_MODEL = "gemini-4-hydrogen"
MAX_SIDE = 512  # pixels; enough for a model to see garment, colour and pattern
N_PER_CLUSTER = 5  # enough to get an idea of a cluster; we never send all members
TIMEOUT_S = 30  # per request, then fall back to CLIP; the SDK default is no timeout at all
ATTEMPTS = 2  # the SDK default is 5 with exponential backoff: minutes of silence on a 429

CLUSTER_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "2 to 5 words a merchandiser would use"},
        "attributes": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["name", "attributes", "confidence"],
}

EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"result": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["result", "text"],
            },
        }
    },
    "required": ["explanations"],
}

CLUSTER_PROMPT = (
    "These {n} product photos are the most typical members of one cluster found by k-means "
    "on image embeddings, with no labels. Give the cluster a short name (2 to 5 words) that a "
    "merchandiser would use, and up to 5 visual attributes most of the photos share. If they "
    "share no clear theme, start the name with 'mixed:' and use confidence 'low'."
)

EXPLAIN_PROMPT = (
    "Image 0 is a search query. Images 1 to {k} are the results a visual search engine "
    "returned for it. For each result, write one short sentence: what it visibly shares with "
    "the query, and the main difference. Only describe what you can see in the images."
)


class LLMUnavailable(RuntimeError):
    """The optional LLM step cannot run: package missing, no API key, or the call failed."""


def _client():
    """A Gemini client. Imported lazily so the core install does not need google-genai."""
    try:
        from dotenv import find_dotenv, load_dotenv
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise LLMUnavailable("The LLM step needs the 'llm' extra: uv sync --extra llm") from e
    load_dotenv(find_dotenv(usecwd=True))  # real environment variables take precedence
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMUnavailable("No GEMINI_API_KEY. Copy .env.example to .env and paste your key "
                             "from https://aistudio.google.com/apikey")
    http = types.HttpOptions(timeout=TIMEOUT_S * 1000,
                             retry_options=types.HttpRetryOptions(attempts=ATTEMPTS))
    return genai.Client(api_key=key, http_options=http)


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)  # stderr, so stdout stays clean for piping


def _model(model: str | None) -> str:
    return model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL


def _image_part(source) -> dict:
    """Decode through the shared loader, downscale, and wrap as an inline base64 JPEG."""
    im = load_image(source)
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return {"type": "image", "data": base64.b64encode(buf.getvalue()).decode("ascii"),
            "mime_type": "image/jpeg"}


def _ask_json(client, model: str, contents: list, schema: dict) -> dict:
    """One request with text and images in order; the reply must match `schema`."""
    parts = [{"type": "text", "text": c} if isinstance(c, str) else c for c in contents]
    try:
        resp = client.interactions.create(
            model=model, input=parts, generation_config={"temperature": 0},
            response_format={"type": "text", "mime_type": "application/json", "schema": schema},
            timeout=TIMEOUT_S)
    except Exception as e:  # network, quota (429), unknown model (404), timeout, ...
        msg = str(e)
        hint = ""
        if "503" in msg or "429" in msg:
            hint = "\nThe model is busy or you hit the rate limit: wait a minute and try again."
        if "503" in msg or "404" in msg:
            hint += ("\nTo use another model: `vsim llm-models` lists the ones your key can "
                     "call; put one in .env as GEMINI_MODEL=...")
        raise LLMUnavailable(f"Gemini call failed ({model}): {type(e).__name__}: {e}{hint}") from e
    return json.loads(resp.output_text)


def available_models() -> list[str]:
    """Gemini models this API key can see. Model names change often, and Google retires old
    ones for new keys, so ask the API instead of hardcoding a list."""
    client = _client()
    try:
        models = list(client.models.list())
    except Exception as e:
        raise LLMUnavailable(f"Could not list models: {type(e).__name__}: {e}") from e
    names = (m.name.removeprefix("models/") for m in models)
    return sorted(n for n in names if n.startswith("gemini"))


def _fallback_notice(e: Exception, what: str) -> None:
    _progress(f"{e}\n-> Gemini unavailable; using the CLIP {what} instead.")


def label_clusters(dataset_id: str, n_per_cluster: int = N_PER_CLUSTER,
                   root: str | Path | None = None, model: str | None = None) -> list[dict]:
    """Name every cluster of a `preprocess`ed dataset with Gemini; saves `llm_labels.json`.

    For each cluster we send the `n_per_cluster` members closest to the cluster mean: the
    most typical images, so the name describes the bulk of the cluster, not its edges.

    If Gemini fails, that cluster and every later one get their CLIP label instead
    (`source: "clip"`). We stop asking after the first failure: when the service is down,
    waiting for a timeout on every cluster helps nobody.
    """
    ds = load_dataset(dataset_id, root)
    paths = {str(f.id): f.path for f in list_images(ds["summary"]["folder"])}
    ids = [str(x) for x in ds["ids"]]
    emb, assign = ds["emb"], ds["assign"].astype(int)
    model = _model(model)
    try:
        client = _client()
    except LLMUnavailable as e:
        _fallback_notice(e, "labels")
        client = None
    out = []
    for c, clip_label in enumerate(str(x) for x in ds["labels"]):
        members = np.flatnonzero(assign == c)
        centre = emb[members].mean(0)
        typical = members[np.argsort(-(emb[members] @ centre))[:n_per_cluster]]
        sample = [ids[i] for i in typical]
        row = {"cluster": c, "clip_label": clip_label, "llm_name": clip_label,
               "attributes": [], "confidence": None, "source": "clip", "sample_ids": sample}
        if client is not None:
            _progress(f"cluster {c}: asking {model} about {len(sample)} images ...")
            contents = [CLUSTER_PROMPT.format(n=len(sample))]
            contents += [_image_part(paths[i]) for i in sample]
            try:
                answer = _ask_json(client, model, contents, CLUSTER_SCHEMA)
                row.update(llm_name=answer["name"], attributes=answer["attributes"],
                           confidence=answer["confidence"], source="gemini")
            except LLMUnavailable as e:
                _fallback_notice(e, f"labels for cluster {c} onwards")
                client = None
        out.append(row)
    target = Path(ds["dir"]) / "llm_labels.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": model, "clusters": out}, indent=2))
    os.replace(tmp, target)  # atomic, like every other write in the engine
    return out


def explain_results(query: str, results: list, index_path: str | Path,
                    model: str | None = None) -> list[str]:
    """One sentence per search result, in the same order as `results`, from one request.

    If Gemini fails, returns each result's own CLIP explanation (`r.explanation`) instead.
    """
    from .search import Index

    index = Index.load(index_path)
    path_of = {str(i): p for i, p in zip(index.ids, index.paths)}
    contents = [EXPLAIN_PROMPT.format(k=len(results)), "Image 0 (query):", _image_part(query)]
    for n, r in enumerate(results, 1):
        contents += [f"Image {n} (result id {r.id}):", _image_part(path_of[str(r.id)])]
    model = _model(model)
    try:
        client = _client()
        _progress(f"asking {model} about the query and {len(results)} results ...")
        answer = _ask_json(client, model, contents, EXPLAIN_SCHEMA)
    except LLMUnavailable as e:
        _fallback_notice(e, "explanations")
        return [r.explanation for r in results]
    by_number = {e["result"]: e["text"] for e in answer["explanations"]}
    return [by_number.get(n, "(no explanation returned)") for n in range(1, len(results) + 1)]
