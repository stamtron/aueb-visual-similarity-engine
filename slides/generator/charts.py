"""Inline SVG charts and diagrams for deck 2.

No dataset photos: only aggregate numbers, ids and drawn shapes. Every number is read from
experiments/results/*.json, so re-running the experiments updates the slides:

    HF_HUB_OFFLINE=1 uv run python experiments/eval_search.py data/images
    HF_HUB_OFFLINE=1 uv run python experiments/deck_numbers.py data/images
    uv run python slides/generator/deck2.py
"""
import json
import math
from pathlib import Path

RES = Path(__file__).parents[2] / "experiments" / "results"
EVAL = {r["config"]: r for r in json.loads((RES / "search_eval.json").read_text())}
DECK = json.loads((RES / "deck_numbers.json").read_text())

C1, C2, C3 = "#2fa587", "#c86f2c", "#5580d8"   # CLIP, DINOv2, third group
RED = "#d64545"
INK, MUTED, GRID, SURF, DIM = "#f4f7fb", "#a9b8cb", "#26384d", "#0e1c2f", "#3a4d63"
FONT = 'font-family="Inter,ui-sans-serif,system-ui,sans-serif"'


def _svg(w, h, body, label, frame=True):
    style = (f"background:{SURF};border:1px solid {GRID};border-radius:14px" if frame else "")
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" {FONT} '
            f'style="width:100%;height:auto;display:block;{style}">{body}</svg>')


def _t(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def _hbar(x, y, w, h, fill, tip):
    """Horizontal bar, rounded data end, square at the baseline, with a hover tooltip."""
    if w <= 0:
        return ""
    r = min(4, w / 2, h / 2)
    d = (f"M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} "
         f"Q{x + w},{y + h} {x + w - r},{y + h} H{x} Z")
    return f'<path d="{d}" fill="{fill}"><title>{tip}</title></path>'


def _legend(items, x, y):
    out = []
    for name, col in items:
        out += [f'<rect x="{x}" y="{y - 11}" width="12" height="12" rx="2" fill="{col}"/>',
                _t(x + 18, y, name, 13)]
        x += 30 + 8 * len(name)
    return "".join(out)


# ----------------------------------------------------------------------------- the idea
def embedding_space(photo: str | None = None):
    """Illustrative 2-D embedding space: three groups, and cosine as an angle.

    If `photo` (a path relative to the deck) is given, the real product photo sits in the
    space as one of the points, so the step from image to point is visible.
    """
    w, h, ox, oy = 520, 330, 50, 290
    groups = [("tops & t-shirts", C1, 170, 70,
               [(0, 0), (22, 14), (-14, 24), (14, -18), (34, 2), (-6, -14)]),
              ("sneakers", C2, 380, 235, [(0, 0), (-18, 12), (14, 16), (-8, -16), (22, -4)]),
              ("bags", C3, 360, 80, [(0, 0), (16, 16), (-14, 10), (8, -14)])]
    b = [f'<line x1="{ox}" y1="{oy}" x2="{w - 20}" y2="{oy}" stroke="{GRID}" stroke-width="1"/>',
         f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="20" stroke="{GRID}" stroke-width="1"/>']
    me, mate, s = (118, 130), (192, 84), (380, 235)  # the photo, a near neighbour, a sneaker
    for (px, py), col in ((me, C1), (mate, C1), (s, C2)):
        b.append(f'<line x1="{ox}" y1="{oy}" x2="{px}" y2="{py}" stroke="{col}" '
                 f'stroke-width="2" stroke-dasharray="4 4" opacity=".75"/>')
    b.append(_t(150, 200, "similar tops: small angle, cos ≈ 0.9", 13, MUTED))
    b.append(_t(ox, oy + 22, "top vs sneaker: large angle, cos ≈ 0.2", 13, MUTED))
    for name, col, cx, cy, pts in groups:
        for dx, dy in pts:
            b.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="7" fill="{col}" '
                     f'stroke="{SURF}" stroke-width="2"><title>{name}</title></circle>')
        b.append(_t(cx + 48, cy + 5, name, 15, INK, weight=600))
    if photo:
        x, y, sz = me[0] - 36, me[1] - 36, 72
        b.append(f'<rect x="{x - 3}" y="{y - 3}" width="{sz + 6}" height="{sz + 6}" rx="8" '
                 f'fill="#fff" stroke="{C1}" stroke-width="3"/>'
                 f'<image href="{photo}" x="{x}" y="{y}" width="{sz}" height="{sz}" '
                 f'preserveAspectRatio="xMidYMid slice"><title>this photo</title></image>')
        b.append(f'<text x="{me[0]}" y="{y + sz + 20}" font-size="13" font-weight="650" '
                 f'fill="{C1}" text-anchor="middle" stroke="{SURF}" stroke-width="4" '
                 'paint-order="stroke">this photo</text>')
    b.append(_t(ox, oy + 40, "illustration: 512 dimensions drawn as 2", 12, MUTED))
    return _svg(w, h + 30, "".join(b), "Embedding space illustration")


# ----------------------------------------------------------------------------- search
def _cells():
    """Fixed, hand-placed points around 7 cell centres, for the IVF illustration."""
    cents = [(70, 70), (190, 55), (320, 80), (95, 190), (215, 170), (345, 200), (230, 265)]
    offs = [(-22, -10), (14, -18), (24, 8), (-6, 20), (8, 2), (-18, 14), (20, 22)]
    pts = []
    for ci, (cx, cy) in enumerate(cents):
        for j, (dx, dy) in enumerate(offs[: 5 + ci % 3]):
            pts.append((cx + dx * (1 + 0.15 * (ci % 2)), cy + dy * (1 - 0.1 * (j % 2)), ci))
    return cents, pts


def ivf_diagram():
    """Brute force vs IVF: the same points, compared all vs only in the nearest cells."""
    cents, pts = _cells()
    q = (250, 128)
    near = sorted(range(len(cents)), key=lambda i: math.dist(q, cents[i]))[:2]
    panels = []
    for p, title in enumerate(("Brute force: compare with every vector",
                               "IVF index: find the nearest cells, compare only there")):
        ox = p * 430
        b = [_t(ox + 14, 24, title, 13, INK, weight=600)]
        for i, (cx, cy) in enumerate(cents):
            if p == 1:
                on = i in near
                b.append(f'<circle cx="{ox + cx}" cy="{cy + 20}" r="44" fill="{C1 if on else "none"}" '
                         f'fill-opacity="{.12 if on else 0}" stroke="{C1 if on else DIM}" '
                         f'stroke-dasharray="{"" if on else "3 4"}"/>')
                b.append(f'<path d="M{ox + cx - 5},{cy + 20} h10 M{ox + cx},{cy + 15} v10" '
                         f'stroke="{INK if on else MUTED}" stroke-width="2"/>')
        for x, y, ci in pts:
            on = p == 0 or ci in near
            if on:
                b.append(f'<line x1="{ox + q[0]}" y1="{q[1] + 20}" x2="{ox + x:.0f}" y2="{y + 20:.0f}" '
                         f'stroke="{C2}" stroke-opacity=".35"/>')
        for x, y, ci in pts:
            on = p == 0 or ci in near
            b.append(f'<circle cx="{ox + x:.0f}" cy="{y + 20:.0f}" r="4.5" '
                     f'fill="{INK if on else DIM}"/>')
        b.append(f'<path d="M{ox + q[0]},{q[1] + 10} l4,7 8,1 -6,6 2,8 -8,-4 -8,4 2,-8 -6,-6 8,-1z" '
                 f'fill="{C2}"/>')
        n_cmp = len(pts) if p == 0 else len(cents) + sum(1 for *_, c in pts if c in near)
        b.append(_t(ox + 14, 322, f"{n_cmp} comparisons of {len(pts)} vectors" if p == 0 else
                    f"{len(cents)} centres + {n_cmp - len(cents)} vectors = {n_cmp} comparisons",
                    12, MUTED))
        panels.append("".join(b))
    sep = f'<line x1="430" y1="14" x2="430" y2="326" stroke="{GRID}"/>'
    return _svg(860, 336, panels[0] + sep + panels[1], "Brute force versus an IVF index")


# ----------------------------------------------------------------------------- clustering
def _box(x, y, w, h, title, sub="", hi=False):
    """A pipeline step: rounded box, bold title, optional muted second line."""
    col = C1 if hi else GRID
    ty = y + h / 2 + (-4 if sub else 5)
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#0b1626" '
           f'stroke="{col}" stroke-width="{2 if hi else 1.2}"/>',
           _t(x + w / 2, ty, title, 14, "#72e0c1" if hi else INK, "middle", 650)]
    if sub:
        out.append(_t(x + w / 2, ty + 18, sub, 12, MUTED, "middle"))
    return "".join(out)


def _arrow(x1, y1, x2, y2, dashed=False):
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{MUTED}" stroke-width="1.5"'
            f'{dash} marker-end="url(#ah)"/>')


def cluster_pipeline(k_range, n_seeds, min_ari, top_m):
    """The two clustering functions as one diagram: preprocess (once) and assign (per image)."""
    cl = DECK["clustering"]
    bw, bh, gap, x0 = 128, 66, 30, 21
    xs = [x0 + i * (bw + gap) for i in range(6)]
    y1, y2 = 52, 222
    b = ['<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
         f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="{MUTED}"/></marker></defs>',
         _t(x0, 34, "ONCE PER FOLDER · preprocess(folder)", 12, MUTED, weight=700),
         _t(x0, 204, "EVERY NEW IMAGE · assign(url)", 12, MUTED, weight=700)]
    top = [("photo folder", f"{cl['n_images']} images", False),
           ("load + embed", "one vector each", True),
           (f"k-means, K={k_range[0]}–{k_range[-1]}", f"{n_seeds} seeds per K", False),
           (f"pick K = {cl['k']}", f"seeds agree (ARI≥{min_ari})", True),
           ("name clusters", "tags with top lift", False),
           ("save store", "clusters + outlier cut", False)]
    for i, (t, s, hi) in enumerate(top):
        b.append(_box(xs[i], y1, bw, bh, t, s, hi))
        if i:
            b.append(_arrow(xs[i - 1] + bw + 2, y1 + bh / 2, xs[i] - 3, y1 + bh / 2))
    bot = [("new image", "a URL or a file", False),
           ("load + embed", "same code as above", True),
           ("cosine to all", "stored members", False)]
    for i, (t, s, hi) in enumerate(bot):
        b.append(_box(xs[i], y2, bw, bh, t, s, hi))
        if i:
            b.append(_arrow(xs[i - 1] + bw + 2, y2 + bh / 2, xs[i] - 3, y2 + bh / 2))
    # the store feeds the per-image lane
    sx, cx = xs[5] + bw / 2, xs[2] + bw / 2
    b.append(f'<path d="M{sx},{y1 + bh + 2} V{y1 + bh + 40} H{cx} V{y2 - 4}" fill="none" '
             f'stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="4 4" marker-end="url(#ah)"/>')
    b.append(_t((sx + cx) / 2, y1 + bh + 34, "members, their clusters, outlier cut", 12, MUTED,
                "middle"))
    # decision diamond
    dx, dy, hw, hh = xs[3] + 62, y2 + bh / 2, 62, 44
    b.append(_arrow(xs[2] + bw + 2, dy, dx - hw - 3, dy))
    b.append(f'<path d="M{dx - hw},{dy} L{dx},{dy - hh} L{dx + hw},{dy} L{dx},{dy + hh}z" '
             f'fill="#0b1626" stroke="{C2}" stroke-width="2"/>')
    b.append(_t(dx, dy - 3, "best cosine", 13, INK, "middle", 650))
    b.append(_t(dx, dy + 14, "≥ cut?", 13, INK, "middle", 650))
    # outcomes
    ox, ow = xs[4] + 14, bw + gap + bw - 14
    yes_y, no_y = y2 - 26, y2 + bh - 4
    b.append(_box(ox, yes_y, ow, 56, f"join the cluster with best top-{top_m}",
                  "mean similarity · return its name", True))
    b.append(_box(ox, no_y, ow, 48, "outlier", "too far from everything"))
    b.append(_arrow(dx + hw, dy, ox - 3, yes_y + 28))
    b.append(_arrow(dx + hw, dy, ox - 3, no_y + 24))
    b.append(_t(dx + hw + 14, dy - 18, "yes", 12, C1, weight=700))
    b.append(_t(dx + hw + 14, dy + 28, "no", 12, C2, weight=700))
    b.append(_t(x0, 336, "Outlier cut: the 2nd percentile of each stored photo’s cosine to its own "
                "nearest neighbour. The same image twice gives the same answer, with no new write.",
                12, MUTED))
    return _svg(960, 350, "".join(b), "Clustering pipeline: preprocess once, assign each new image")


def cluster_map():
    """Every image as a dot on a 2-D t-SNE map; each k-means cluster named where it sits.

    One colour for all dots: K is often above 8, and that many categorical colours cannot
    be told apart. Direct labels carry identity instead.
    """
    cl = DECK["clustering"]
    w, h, pad = 560, 300, 18
    X = lambda v: pad + v * (w - 2 * pad)
    Y = lambda v: pad + (1 - v) * (h - 2 * pad)
    b = []
    for x, y, a in cl["map"]:
        b.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="2.3" fill="{C1}" fill-opacity=".55"/>')
    for c, info in enumerate(cl["clusters"]):
        xs = sorted(p[0] for p in cl["map"] if p[2] == c)
        ys = sorted(p[1] for p in cl["map"] if p[2] == c)
        mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
        name = info["label"].split(": ", 1)[-1]
        half = len(name) * 3.9 + 6  # approx. half the label width at 13 px
        tx = min(max(X(mx), half), w - half)
        b.append(f'<text x="{tx:.1f}" y="{Y(my):.1f}" font-size="13" font-weight="650" '
                 f'fill="{INK}" text-anchor="middle" stroke="{SURF}" stroke-width="4" '
                 f'paint-order="stroke">{name}<title>{info["label"]} · {info["size"]} images'
                 f'</title></text>')
    return _svg(w, h, "".join(b), f"Map of {cl['n_images']} images in {cl['k']} clusters")


def zero_shot_bars():
    """CLIP garment probabilities for the deck's one photo, with no training."""
    rows = DECK["zero_shot"]["garment"]
    w, x0, x1 = 420, 120, 360
    b = [_t(14, 24, "“a photo of a …”  → CLIP probability", 13, INK, weight=600)]
    y = 44
    for name, v in rows:
        b.append(_t(x0 - 10, y + 17, name, 13, INK, "end"))
        b.append(_hbar(x0, y, (x1 - x0) * v, 24, C1, f"{name}: {v:.2f}"))
        b.append(_t(x0 + (x1 - x0) * v + 6, y + 17, f"{v:.2f}", 12, INK))
        y += 32
    return _svg(w, y + 8, "".join(b), "Zero-shot garment probabilities")


def lift_chart():
    """Cluster mean vs dataset mean for two garments: why names use lift, not the mean."""
    le = DECK["clustering"]["lift_example"]
    w, x0, x1 = 460, 110, 400
    b = [_t(14, 24, f"Cluster “{le['label'].split(': ', 1)[-1]}”", 13, INK, weight=600),
         _legend([("in this cluster", C1), ("whole dataset", DIM)], 14, 48)]
    y = 62
    for name, cm, gm in le["rows"]:
        b.append(_t(x0 - 10, y + 26, name, 13, INK, "end"))
        b.append(_hbar(x0, y, (x1 - x0) * cm, 20, C1, f"{name} in cluster: {cm:.2f}"))
        b.append(_t(x0 + (x1 - x0) * cm + 6, y + 15, f"{cm:.2f}", 12, INK))
        b.append(_hbar(x0, y + 22, (x1 - x0) * gm, 20, DIM, f"{name} overall: {gm:.2f}"))
        b.append(_t(x0 + (x1 - x0) * gm + 6, y + 37, f"{gm:.2f}", 12, MUTED))
        b.append(_t(w - 14, y + 26, f"lift {cm - gm:+.2f}", 13,
                    C1 if cm - gm == max(r[1] - r[2] for r in le["rows"]) else MUTED, "end", 650))
        y += 58
    return _svg(w, y + 4, "".join(b), "Mean versus lift")


# ----------------------------------------------------------------------------- experiments
def model_bars():
    """P@5 by kind of similarity for the plain (unmasked) models."""
    models = [(n, c) for n, c in (("CLIP ViT-B/32", C1), ("SigLIP2 B/16", C3), ("DINOv2 S/14", C2))
              if n in EVAL]
    rows = [("same product type", "type@5"), ("same colour", "colour@5")]
    w, x0, x1 = 460, 150, 410
    sc = lambda v: (x1 - x0) * v
    b = [_legend([(n.split()[0], c) for n, c in models], 14, 27)]
    top = 44
    y = top + 10
    for name, key in rows:
        b.append(_t(x0 - 10, y + 13 * len(models) + 4, name, 13, INK, "end"))
        for m, col in models:
            v = EVAL[m]["precision"][key]
            b.append(_hbar(x0, y, sc(v), 22, col, f"{m} · {name}: {v:.2f}"))
            b.append(_t(x0 + sc(v) + 6, y + 16, f"{v:.2f}", 12, INK))
            y += 25
        y += 20
    for v in (0, 0.25, 0.5, 0.75):
        x = x0 + sc(v)
        b.insert(0, f'<line x1="{x}" y1="{top}" x2="{x}" y2="{y - 10}" stroke="{GRID}"/>')
        b.append(_t(x, y + 6, f"{v:g}", 11, MUTED, "middle"))
    b.append(_t(w - 14, 27, f"precision@5, {EVAL['CLIP ViT-B/32']['n_images']} images", 12,
                MUTED, "end"))
    return _svg(w, y + 16, "".join(b), "Precision at 5 by model")


def banner_cards():
    """Illustration of the banner trap: query, its clean original, a bannered stranger."""
    def card(x, label, shape, banner, edge):
        s = [f'<rect x="{x}" y="34" width="120" height="140" rx="10" fill="#f4f1ec" '
             f'stroke="{edge}" stroke-width="{3 if edge != GRID else 1}"/>']
        if shape == "tshirt":
            s.append(f'<path d="M{x + 50},58 L{x + 28},70 L{x + 35},88 L{x + 42},84 V140 '
                     f'H{x + 78} V84 L{x + 85},88 L{x + 92},70 L{x + 70},58 '
                     f'Q{x + 60},70 {x + 50},58 Z" fill="{C3}"/>')
        else:
            s.append(f'<rect x="{x + 32}" y="88" width="56" height="52" rx="6" fill="{C2}"/>'
                     f'<path d="M{x + 46},88 v-12 a14,14 0 0 1 28,0 v12" fill="none" '
                     f'stroke="{C2}" stroke-width="5"/>')
        if banner:
            s.append(f'<rect x="{x}" y="146" width="120" height="22" fill="{RED}"/>'
                     + _t(x + 60, 162, "SALE −50%", 13, "#fff", "middle", 800))
        s.append(_t(x + 60, 196, label, 13, INK, "middle", 600))
        return "".join(s)
    b = [card(16, "query", "tshirt", True, GRID),
         card(176, "right answer", "tshirt", False, C1),
         card(336, "bannered stranger", "bag", True, RED),
         _t(236, 222, "same product", 12, C1, "middle"),
         _t(396, 222, "same text only", 12, RED, "middle"),
         _t(16, 22, "Which one ranks first?", 13, INK, weight=600)]
    return _svg(472, 234, "".join(b), "Banner trap illustration")


def banner_trap():
    """Share of queries where a stranger with the same SALE banner beats the true match."""
    names = [("CLIP ViT-B/32", "CLIP", C1), ("CLIP + text masking", "CLIP + text mask", C1),
             ("SigLIP2 B/16", "SigLIP2", C3), ("DINOv2 S/14", "DINOv2", C2)]
    rows = [(lab, EVAL[n]["banner_trap"]["banner_wins"], c) for n, lab, c in names if n in EVAL]
    hi = max(0.12, max(v for _, v, _ in rows) * 1.15)
    w, x0, x1 = 460, 150, 420
    sc = lambda v: (x1 - x0) * v / hi
    b = [_t(14, 24, "Queries where the stranger wins", 13, INK, weight=600)]
    y = 42
    for name, v, col in rows:
        b.append(_t(x0 - 10, y + 18, name, 13, INK, "end"))
        b.append(_hbar(x0, y, sc(v), 26, col, f"{name}: {v:.0%}"))
        b.append(_t(x0 + sc(v) + 6, y + 18, f"{v:.0%}", 12, INK))
        y += 34
    for v in (0, 0.05, 0.10):
        x = x0 + sc(v)
        b.insert(0, f'<line x1="{x}" y1="38" x2="{x}" y2="{y}" stroke="{GRID}"/>')
        b.append(_t(x, y + 16, f"{v:.0%}", 11, MUTED, "middle"))
    return _svg(w, y + 28, "".join(b), "Banner trap: share of queries won by a stranger")


def k_stability():
    """Seed-to-seed ARI by K, from the same `choose_k` run that `preprocess` does."""
    cl = DECK["clustering"]
    tab, chosen = cl["k_selection"], cl["k"]
    ks = [r["k"] for r in tab]
    ari = [r["ari"] for r in tab]
    w, h, x0, x1, y0, y1 = 460, 260, 50, 440, 220, 46
    lo, hi = 0.4, 0.9
    X = lambda k: x0 + (x1 - x0) * (k - ks[0]) / (ks[-1] - ks[0])
    Y = lambda v: y0 - (y0 - y1) * (v - lo) / (hi - lo)
    b = [_t(14, 24, "Do 5 random seeds give the same clusters?", 13, INK, weight=600)]
    for v in (0.5, 0.6, 0.7, 0.8):
        b.append(f'<line x1="{x0}" y1="{Y(v)}" x2="{x1}" y2="{Y(v)}" stroke="{GRID}"/>')
        b.append(_t(x0 - 8, Y(v) + 4, f"{v:.1f}", 11, MUTED, "end"))
    b.append(f'<line x1="{x0}" y1="{Y(0.8)}" x2="{x1}" y2="{Y(0.8)}" stroke="{MUTED}" '
             f'stroke-dasharray="5 4"/>')
    b.append(_t(x1, Y(0.8) - 6, "“stable” bar: 0.8", 11, MUTED, "end"))
    for k in ks:
        b.append(_t(X(k), y0 + 18, str(k), 11, MUTED, "middle"))
    b.append(_t((x0 + x1) / 2, y0 + 36, "number of clusters K", 12, MUTED, "middle"))
    yl = (y0 + y1) / 2
    b.append(f'<text x="14" y="{yl}" font-size="12" fill="{MUTED}" text-anchor="middle" '
             f'transform="rotate(-90 14 {yl})">agreement between seeds (ARI)</text>')
    pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in zip(ks, ari))
    b.append(f'<polyline points="{pts}" fill="none" stroke="{C1}" stroke-width="2"/>')
    for k, v in zip(ks, ari):
        big = k == chosen
        b.append(f'<circle cx="{X(k):.1f}" cy="{Y(v):.1f}" r="{7 if big else 4.5}" '
                 f'fill="{C2 if big else C1}" stroke="{SURF}" stroke-width="2">'
                 f'<title>K={k}: ARI {v:.2f}</title></circle>')
    cv = dict(zip(ks, ari))[chosen]
    b.append(_t(X(chosen), Y(cv) + 24, f"chosen: K = {chosen} ({cv:.2f})", 12, INK, "middle", 600))
    return _svg(w, h + 20, "".join(b), "Cluster stability by K")


