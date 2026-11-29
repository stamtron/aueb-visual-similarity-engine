"""Inline SVG charts for deck 2. No photos: only aggregate numbers and diagrams."""

C1, C2, C3 = "#2fa587", "#c86f2c", "#5580d8"   # CLIP, DINOv2, third group
INK, MUTED, GRID, SURF = "#f4f7fb", "#a9b8cb", "#26384d", "#0e1c2f"
FONT = 'font-family="Inter,ui-sans-serif,system-ui,sans-serif"'


def _svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{label}" {FONT} '
            f'style="width:100%;height:auto;display:block;background:{SURF};'
            f'border:1px solid {GRID};border-radius:14px">{body}</svg>')


def _t(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')


def _hbar(x, y, w, h, fill, tip):
    """Horizontal bar, rounded data end, square at the baseline, with a hover tooltip."""
    r = min(4, w / 2, h / 2)
    if w <= 0:
        return ""
    d = (f"M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} "
         f"Q{x + w},{y + h} {x + w - r},{y + h} H{x} Z")
    return f'<path d="{d}" fill="{fill}"><title>{tip}</title></path>'


def embedding_space():
    """Illustrative 2-D embedding space: three groups, and cosine as an angle."""
    w, h, ox, oy = 460, 300, 60, 260
    groups = [("dresses", C1, 150, 50, [(0, 0), (18, 12), (-10, 20), (12, -14), (28, 2), (-4, -10)]),
              ("sneakers", C2, 330, 205, [(0, 0), (-16, 10), (12, 14), (-6, -14), (20, -4)]),
              ("bags", C3, 300, 70, [(0, 0), (14, 14), (-12, 8), (6, -12)])]
    b = [f'<line x1="{ox}" y1="{oy}" x2="{w - 20}" y2="{oy}" stroke="{GRID}" stroke-width="1"/>',
         f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="20" stroke="{GRID}" stroke-width="1"/>']
    # two vectors: dress A and dress B (small angle), dress A and a sneaker (large angle)
    a, bb, s = (150, 50), (168, 62), (330, 205)
    for (px, py), col in ((a, C1), (bb, C1), (s, C2)):
        b.append(f'<line x1="{ox}" y1="{oy}" x2="{px}" y2="{py}" stroke="{col}" '
                 f'stroke-width="2" stroke-dasharray="4 4" opacity=".75"/>')
    b.append(_t(180, 150, "two dresses: small angle, cos ≈ 0.9", 12, MUTED))
    b.append(_t(ox, oy + 20, "dress vs sneaker: large angle, cos ≈ 0.2", 12, MUTED))
    for name, col, cx, cy, pts in groups:
        for dx, dy in pts:
            b.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="6" fill="{col}" '
                     f'stroke="{SURF}" stroke-width="2"><title>{name}</title></circle>')
        b.append(_t(cx + 44, cy + 5, name, 14, INK, weight=600))
    b.append(_t(ox, oy + 38, "illustration: 512 dimensions drawn as 2", 12, MUTED))
    return _svg(w, h + 30, "".join(b), "Embedding space illustration")


def model_bars():
    """P@5 by kind of similarity, CLIP vs DINOv2 (experiments/results/search_eval.json)."""
    rows = [("same product type", 0.546, 0.624), ("same colour", 0.218, 0.148)]
    w, lx, x0, x1 = 460, 14, 150, 400
    sc = lambda v: (x1 - x0) * v
    b = [f'<rect x="{lx}" y="16" width="12" height="12" rx="2" fill="{C1}"/>',
         _t(lx + 18, 27, "CLIP", 13), f'<rect x="{lx + 70}" y="16" width="12" height="12" rx="2" '
         f'fill="{C2}"/>', _t(lx + 88, 27, "DINOv2", 13),
         _t(w - 14, 27, "precision@5, 998 H&amp;M images", 12, MUTED, "end")]
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + sc(v)
        b.append(f'<line x1="{x}" y1="44" x2="{x}" y2="196" stroke="{GRID}" stroke-width="1"/>')
        b.append(_t(x, 214, f"{v:g}", 11, MUTED, "middle"))
    y = 54
    for name, c, d in rows:
        b.append(_t(x0 - 10, y + 36, name, 13, INK, "end"))
        for v, col, m in ((c, C1, "CLIP"), (d, C2, "DINOv2")):
            b.append(_hbar(x0, y, sc(v), 26, col, f"{m} · {name}: {v:.2f}"))
            b.append(_t(x0 + sc(v) + 6, y + 18, f"{v:.2f}", 12, INK))
            y += 28
        y += 22
    return _svg(w, 226, "".join(b), "Precision at 5: CLIP vs DINOv2")


def k_stability():
    """Seed-to-seed ARI by K on the H&M sample (aggregate numbers only)."""
    ks = list(range(4, 13))
    ari = [0.625, 0.495, 0.646, 0.634, 0.695, 0.720, 0.685, 0.673, 0.691]
    w, h, x0, x1, y0, y1 = 460, 260, 50, 440, 220, 40
    lo, hi = 0.45, 0.80
    X = lambda k: x0 + (x1 - x0) * (k - 4) / 8
    Y = lambda v: y0 - (y0 - y1) * (v - lo) / (hi - lo)
    b = [_t(14, 24, "Do different random seeds agree? (ARI, higher = more stable)", 13, INK, weight=600)]
    for v in (0.5, 0.6, 0.7, 0.8):
        b.append(f'<line x1="{x0}" y1="{Y(v)}" x2="{x1}" y2="{Y(v)}" stroke="{GRID}"/>')
        b.append(_t(x0 - 8, Y(v) + 4, f"{v:.1f}", 11, MUTED, "end"))
    for k in ks:
        b.append(_t(X(k), y0 + 18, str(k), 11, MUTED, "middle"))
    b.append(_t((x0 + x1) / 2, y0 + 36, "number of clusters K", 12, MUTED, "middle"))
    pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in zip(ks, ari))
    b.append(f'<polyline points="{pts}" fill="none" stroke="{C1}" stroke-width="2"/>')
    for k, v in zip(ks, ari):
        big = k == 9
        b.append(f'<circle cx="{X(k):.1f}" cy="{Y(v):.1f}" r="{7 if big else 4.5}" '
                 f'fill="{C2 if big else C1}" stroke="{SURF}" stroke-width="2">'
                 f'<title>K={k}: ARI {v:.2f}</title></circle>')
    b.append(_t(X(9), Y(0.72) - 14, "chosen: K = 9 (0.72)", 12, INK, "middle", 600))
    return _svg(w, h + 20, "".join(b), "Cluster stability by K")


def banner_trap():
    """Share of queries where a stranger with the same SALE banner beats the true match."""
    rows = [("CLIP", 0.10), ("CLIP + text mask", 0.04), ("DINOv2", 0.0)]
    w, x0, x1 = 460, 150, 420
    sc = lambda v: (x1 - x0) * v / 0.12
    b = [_t(14, 24, "“SALE −50%” stranger beats the real match", 13, INK, weight=600)]
    for v in (0, 0.05, 0.10):
        x = x0 + sc(v)
        b.append(f'<line x1="{x}" y1="40" x2="{x}" y2="146" stroke="{GRID}"/>')
        b.append(_t(x, 164, f"{v:.0%}", 11, MUTED, "middle"))
    y = 48
    for name, v in rows:
        b.append(_t(x0 - 10, y + 18, name, 13, INK, "end"))
        b.append(_hbar(x0, y, sc(v), 26, C1 if name.startswith("CLIP") else C2, f"{name}: {v:.0%}"))
        b.append(_t(x0 + sc(v) + 6, y + 18, f"{v:.0%}", 12, INK))
        y += 34
    return _svg(w, 176, "".join(b), "Banner trap: share of queries won by a stranger")
