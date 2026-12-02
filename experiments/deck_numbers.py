"""Every number and diagram input that deck 2 (slides/vsim_interview_example.html) shows,
recomputed from the images, so no slide quotes a number we cannot reproduce.

    HF_HUB_OFFLINE=1 uv run python experiments/deck_numbers.py data/images

Writes experiments/results/deck_numbers.json, which slides/generator/charts.py reads.
Only ids, scores, tags and aggregate numbers are stored: no images.

What it measures, and why each is in the deck:

1. A real search: hold one photo out of the index and query with it. A held-out query is
   the honest demo; querying with an indexed photo just finds itself at score 1.0.
2. Zero-shot tags for that photo: what CLIP says it is, with no training (plus the first
   64 values of its embedding, for the cover strip).
3. Clustering exactly as `preprocess` does it (K table, labels, sizes), plus a 2-D t-SNE
   layout of the embeddings so the slide can draw the clusters as a map.
4. Lift: for one cluster, the garment with the highest mean probability vs the one with
   the highest lift. Shows why naming by plain mean calls every cluster "dress".
5. Why approximate indexes (FAISS IVF) are fast: a tiny numpy IVF on the real embeddings,
   to measure what share of the vectors it compares and how much of the true top 5 it keeps.
6. Brute-force query time as the catalogue grows (synthetic unit vectors, d = 512): the
   cost is linear in N, which is the whole reason vector indexes exist.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from vsim import tags as tagmod
from vsim.clustering import preprocess, store_root
from vsim.embedding import embed
from vsim.images import list_images, load_image
from vsim.search import build_index, search

OUT = Path(__file__).parent / "results" / "deck_numbers.json"
QUERY_ID = 433444007  # the query photo deck 2 shows (slides/figures/, with its top 3)


def search_example(folder: Path, k: int = 3) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        gallery = Path(tmp) / "gallery"
        gallery.mkdir()
        for f in list_images(folder):
            if f.id != QUERY_ID:
                (gallery / f.path.name).symlink_to(f.path.resolve())
        idx = build_index(gallery, Path(tmp) / "index.npz")
        res = search(str(folder / f"{QUERY_ID}.jpg"), k, idx)
    return [{"id": r.id, "score": round(r.score, 3), "why": r.explanation} for r in res]


def zero_shot(folder: Path, top: int = 4) -> dict:
    e = embed([load_image(folder / f"{QUERY_ID}.jpg")], "clip-b32")
    p = e.tag_probs[0]
    out = {}
    for cat in ("garment", "colour", "pattern"):
        idx = [i for i, n in enumerate(tagmod.TAG_NAMES) if n.startswith(cat + ":")]
        best = sorted(idx, key=lambda i: -p[i])[:top]
        out[cat] = [[tagmod.TAG_NAMES[i].split(":", 1)[1], round(float(p[i]), 3)] for i in best]
    # The first values of the real vector, drawn as the strip on the deck's cover.
    out["embedding_head"] = [round(float(v), 4) for v in e.emb[0][:64]]
    out["dim"] = int(e.emb.shape[1])
    return out


def clustering(folder: Path) -> tuple[dict, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        ds = preprocess(folder, root=tmp)
        d = store_root(tmp) / ds
        summary = json.loads((d / "summary.json").read_text())
        with np.load(d / "clusters.npz", allow_pickle=False) as z:
            emb, probs, assign = z["emb"], z["tag_probs"], z["assign"]
    xy = TSNE(2, metric="cosine", init="pca", random_state=0, perplexity=30).fit_transform(emb)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))

    # Lift: per cluster, the garment with the highest mean probability vs the highest lift.
    # The example for the slide is the disagreeing cluster with the largest gap in mean.
    garm = [i for i, n in enumerate(tagmod.TAG_NAMES) if n.startswith("garment:")]
    gmean = probs.mean(0)
    term = lambda i: tagmod.TAG_NAMES[i].split(":", 1)[1]
    per_cluster, lift_ex, gap = [], None, -1.0
    for c in range(summary["k"]):
        m = probs[assign == c].mean(0)
        by_mean = max(garm, key=lambda i: m[i])
        by_lift = max(garm, key=lambda i: m[i] - gmean[i])
        per_cluster.append([summary["clusters"][c]["label"], term(by_mean), term(by_lift)])
        if by_mean != by_lift and m[by_mean] - m[by_lift] > gap:
            gap = float(m[by_mean] - m[by_lift])
            lift_ex = {"cluster": c, "label": summary["clusters"][c]["label"],
                       "rows": [[term(i), round(float(m[i]), 3), round(float(gmean[i]), 3)]
                                for i in (by_mean, by_lift)]}
    out = {
        "n_images": len(emb),
        "k": summary["k"],
        "k_selection": summary["k_selection"],
        "clusters": [{"label": c["label"], "size": c["size"]} for c in summary["clusters"]],
        "map": [[round(float(x), 3), round(float(y), 3), int(a)] for (x, y), a in zip(xy, assign)],
        "lift_example": lift_ex,
        "mean_vs_lift": per_cluster,
    }
    return out, emb


def ivf(emb: np.ndarray, nlist: int = 32, k: int = 5) -> dict:
    """A minimal inverted-file index: k-means cells, search only the nprobe nearest cells."""
    km = KMeans(nlist, n_init=3, random_state=0).fit(emb)
    cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    cell = km.labels_
    rows = []
    for nprobe in (1, 2, 4, 8):
        hits, compared = 0, 0
        for q in range(len(emb)):
            sims = emb @ emb[q]
            sims[q] = -9
            truth = set(np.argsort(-sims)[:k])
            probe = np.argsort(-(cent @ emb[q]))[:nprobe]
            cand = np.flatnonzero(np.isin(cell, probe) & (np.arange(len(emb)) != q))
            got = cand[np.argsort(-sims[cand])[:k]]
            hits += len(truth & set(got))
            compared += nlist + len(cand)
        rows.append({"nprobe": nprobe, "recall@5": round(hits / (k * len(emb)), 3),
                     "share_compared": round(compared / (len(emb) * (len(emb) - 1)), 3)})
    return {"n": len(emb), "nlist": nlist, "rows": rows}


def brute_force_scaling(d: int = 512, reps: int = 20) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        x = rng.standard_normal((n, d), dtype=np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        q = x[0].copy()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            s = x @ q
            np.argpartition(-s, 10)[:10]
            ts.append(time.perf_counter() - t0)
        out.append({"n": n, "ms": round(float(np.median(ts)) * 1e3, 3),
                    "mb": round(x.nbytes / 1e6)})
        del x
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    res = {"query_id": QUERY_ID}
    res["search_example"] = search_example(a.folder)
    res["zero_shot"] = zero_shot(a.folder)
    res["clustering"], emb = clustering(a.folder)
    res["ivf"] = ivf(emb)
    res["brute_force"] = brute_force_scaling()
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "clustering"}, indent=1))
    print({k: v for k, v in res["clustering"].items() if k != "map"})


if __name__ == "__main__":
    main()
