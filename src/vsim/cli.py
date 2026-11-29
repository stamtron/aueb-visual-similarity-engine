"""Command line: `vsim index|search|cluster|assign|clusters|llm-labels|llm-models`."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .models import DEFAULT_MODEL, MODEL_ALIASES


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vsim", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_opts(sp):
        sp.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"alias ({', '.join(MODEL_ALIASES)}) or full spec")
        sp.add_argument("--text-mask", action="store_true",
                        help="remove overlay text with OCR + inpainting before embedding")

    sp = sub.add_parser("index", help="build a search index from a folder")
    sp.add_argument("folder")
    sp.add_argument("--out", default="index.npz")
    model_opts(sp)

    sp = sub.add_parser("search", help="find the K most similar images to a URL or path")
    sp.add_argument("url")
    sp.add_argument("-k", type=int, default=5)
    sp.add_argument("--index", default="index.npz")
    sp.add_argument("--llm", action="store_true",
                    help="also ask Gemini to explain each result (needs GEMINI_API_KEY)")

    sp = sub.add_parser("cluster", help="cluster a folder, print the dataset id")
    sp.add_argument("folder")
    sp.add_argument("--k", type=int, default=None, help="force K instead of choosing it")
    model_opts(sp)

    sp = sub.add_parser("assign", help="assign an image (URL or path) to a cluster")
    sp.add_argument("url")
    sp.add_argument("dataset_id")
    sp.add_argument("--dry-run", action="store_true", help="do not persist the assignment")

    sp = sub.add_parser("clusters", help="show the clusters of a dataset id")
    sp.add_argument("dataset_id")

    sp = sub.add_parser("llm-labels", help="name each cluster with Gemini (needs GEMINI_API_KEY)")
    sp.add_argument("dataset_id")
    sp.add_argument("-n", type=int, default=5, help="images sent per cluster (a sample, not all)")

    sub.add_parser("llm-models", help="list the Gemini models your GEMINI_API_KEY can call")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        if a.cmd == "index":
            from .search import build_index
            print(build_index(a.folder, a.out, a.model, a.text_mask))
        elif a.cmd == "search":
            from .search import search
            results = search(a.url, a.k, a.index)
            notes = [""] * len(results)
            if a.llm:
                from .llm import explain_results
                notes = explain_results(a.url, results, a.index)
            for r, note in zip(results, notes):
                print(f"{r.id!s:>6}  {r.score:.3f}  {r.explanation}")
                if note and note != r.explanation:  # equal = Gemini failed, CLIP fallback
                    print(f"{'':>6}  gemini: {note}")
        elif a.cmd == "cluster":
            from .clustering import preprocess
            print(preprocess(a.folder, a.model, a.text_mask, k=a.k))
        elif a.cmd == "assign":
            from .clustering import assign
            r = assign(a.url, a.dataset_id, persist=not a.dry_run)
            print(r.label)
            print(f"  best cosine {r.similarity:.3f} (outlier below {r.threshold:.3f}); "
                  f"nearest: {r.nearest_ids}" + ("; already known" if r.already_known else ""),
                  file=sys.stderr)
        elif a.cmd == "clusters":
            from .clustering import load_dataset
            s = load_dataset(a.dataset_id)["summary"]
            for c in s["clusters"]:
                print(f"[{c['cluster']}] {c['label']}  (n={c['size']})  e.g. {c['members'][:8]}")
            if s["k_selection"]:
                print("\nK selection:", json.dumps(s["k_selection"]))
        elif a.cmd == "llm-labels":
            from .llm import label_clusters
            for c in label_clusters(a.dataset_id, a.n):
                if c["source"] == "gemini":
                    print(f"[{c['cluster']}] {c['llm_name']}  ({c['confidence']} confidence; "
                          f"CLIP: {c['clip_label']})  {', '.join(c['attributes'])}")
                else:
                    print(f"[{c['cluster']}] {c['clip_label']}  (CLIP label; Gemini unavailable)")
        elif a.cmd == "llm-models":
            from .llm import available_models
            print("\n".join(available_models()))
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
