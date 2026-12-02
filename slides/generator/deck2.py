"""Build deck 2 (slides/vsim_interview_example.html) from the slide list below.

Usage, from the repo root:
    python slides/generator/deck2.py

The CSS and the navigation script are kept in the HTML itself; this script only rewrites the
slides between them. Edit the CSS in the HTML, edit the content here. Numbers come from
experiments/results/*.json through charts.py, so re-running the experiments updates the deck.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from charts import (
    C1,
    C2,
    EVAL,
    banner_cards,
    banner_trap,
    cluster_map,
    cluster_pipeline,
    embedding_space,
    ivf_diagram,
    k_stability,
    lift_chart,
    model_bars,
    zero_shot_bars,
)
from charts import DECK as R

from vsim.clustering import K_RANGE, MIN_ARI, N_SEEDS, TOP_M
from vsim.llm import N_PER_CLUSTER
from vsim.search import DEFAULT_NEAR_DUP as NEAR_DUP

DECK = Path(__file__).parents[1] / "vsim_interview_example.html"
FOOT = ("AUEB · MSc Data Science · seeing with vectors · "
        "<a href='https://stamtron.github.io'>stamtron.github.io</a>")
PHOTO = ('<img src="figures/hm_433444007.jpg" alt="H&amp;M product photo {}">'
         .format(R["query_id"]))

clip, dino = EVAL["CLIP ViT-B/32"], EVAL["DINOv2 S/14"]
mask = EVAL["CLIP + text masking"]
cl = R["clustering"]
n_img = clip["n_images"]
VIS = '<div class="cols vis"><div>'
S = []  # (eyebrow, title, subtitle, body, tag, cls)


def chips(items, on=()):
    return '<div class="chips">' + "".join(
        f'<span class="chip{" on" if i in on else ""}">{i}</span>' for i in items) + "</div>"


def strip(vals):
    """The real first values of the photo's CLIP vector: teal positive, orange negative."""
    hi = max(abs(v) for v in vals)
    return '<div class="strip">' + "".join(
        f'<i style="background:{C1 if v > 0 else C2};opacity:{0.15 + 0.85 * abs(v) / hi:.2f}"></i>'
        for v in vals) + "</div>"


# ----------------------------------------------------------------------------- intro
zs = R["zero_shot"]
S.append(("AUEB · MSc in Data Science · Deck 2", "Seeing with vectors",
 "Image embeddings, similarity search, clustering, and models that understand images without training",
 strip(zs["embedding_head"])
 + f'<p class="note">The first 64 of the {zs["dim"]} numbers CLIP gives one product photo. '
 "By the end you will know what to do with them.</p>"
 f"<ul style='margin-top:18px'><li>Worked example: <b>vsim</b>, a small engine on {n_img} H&amp;M "
 "product photos, on a laptop CPU · <code>github.com/stamtron/aueb-visual-similarity-engine</code>"
 "</li></ul>",
 "EMBED  /  SEARCH  /  CLUSTER  /  LABEL", "cover"))

S.append(("WHY", "Find and organise images",
 "People can show what they want but not describe it, and most image collections have no labels.",
 '<div class="cols" style="grid-template-columns:1fr 1fr 1fr;gap:3%">'
 '<div class="card"><h3>1 · FIND SIMILAR</h3><ul><li>query image → the K most similar</li>'
 "<li>each with a <b>score</b> and a <b>reason</b></li></ul></div>"
 '<div class="card"><h3>2 · GROUP</h3><ul><li>a folder → clusters</li>'
 "<li>a new image → its cluster, or <b>outlier</b></li></ul></div>"
 '<div class="card"><h3>3 · NAME</h3><ul><li>a cluster → a name a person can read</li>'
 "<li>with no labels at all</li></ul></div></div>"
 '<p class="note" style="margin-top:22px">Where this shows up</p>'
 + chips(["visual shopping (Google Lens)", "“more like this” rails", "duplicate and stolen photos",
          "trust &amp; safety", "catalogue taxonomy", "faster labelling", "data cleaning",
          "defect inspection", "medical “similar cases”"])
 + f'<div class="ex"><b>Our running example: {n_img} H&amp;M clothing photos</b> '
 "(tops, dresses, trousers, underwear, shoes, bags, jewellery) from a public Kaggle dataset. "
 "Every picture and number in this deck comes from them.</div>",
 "ONE IDEA BEHIND ALL THREE: EMBEDDINGS", ""))

S.append(("THE IDEA", "What is an embedding?",
 "A list of numbers that describes an image. Similar images get nearby lists.",
 '<div class="cols vis emb"><div>'
 f'<div class="flow big"><span class="b pic">{PHOTO}</span><span class="a">→</span>'
 '<span class="b hi">pretrained model</span><span class="a">→</span>'
 f'<span class="b">[{zs["embedding_head"][0]:.2f}, {zs["embedding_head"][1]:.2f}, …]<br>'
 f'{zs["dim"]} numbers</span><span class="a">→</span><span class="b">a point in space</span></div>'
 "<ul><li>Pixels are a poor way to compare: a darker photo has different pixels, same content."
 "</li><li>The model puts images where <b>distance means difference in meaning</b>.</li>"
 "<li>Similarity = <b>cosine</b> of the angle between two vectors.</li></ul></div>"
 + embedding_space("figures/hm_433444007.jpg") + "</div>",
 "ONE VECTOR PER IMAGE · CLOSE = SIMILAR", ""))

# ----------------------------------------------------------------------------- search
S.append(("SEARCH", "How image search works",
 "Embed the catalogue once. At query time, embed the query and return its nearest vectors.",
 '<div class="lanes"><span class="lab">once, offline</span><div class="flow">'
 '<span class="b">catalogue</span><span class="a">→</span><span class="b hi">load + embed</span>'
 '<span class="a">→</span><span class="b">vectors + ids + tags</span><span class="a">→</span>'
 '<span class="b">index.npz</span></div>'
 '<span class="lab">every query</span><div class="flow">'
 '<span class="b">query image</span><span class="a">→</span><span class="b hi">load + embed</span>'
 '<span class="a">→</span><span class="b">cosine vs all</span><span class="a">→</span>'
 '<span class="b">top K</span><span class="a">→</span><span class="b">score + reason</span></div></div>'
 f"<ul><li>Embedding {n_img} images: about {clip['embed_s']:.0f} s on a laptop. "
 f"One query: about <b>{clip['search_us']:.0f} µs</b>.</li>"
 "<li><b>Same</b> load + embed code on both lanes, or results drift quietly (train/serve skew).</li>"
 "<li>Raw cosine is not a user-facing score: calibrate it, and flag queries unlike the catalogue.</li></ul>",
 "QUERY → RANKED, SCORED RESULTS", ""))

ex = R["search_example"]


def res_card(i, r):
    # explanation looks like "[near-duplicate (cosine x); ]both: a, b, c[; different ...]"
    both = [p for p in r["why"].split("; ") if p.startswith("both: ")]
    why = both[0][len("both: "):].split(", ") if both else [r["why"].split(";")[0]]
    return (f'<div class="card"><h3>#{i} · <span class="id">{r["id"]}</span></h3>'
            f'<img src="figures/hm_{r["id"]}.jpg" alt="H&amp;M result {r["id"]}">'
            f'<span class="sc">{r["score"]:.2f}</span>'
            f'<span class="bar"><i style="width:{100 * r["score"]:.0f}%"></i></span>'
            f'{chips(why)}</div>')


S.append(("SEARCH", "A real search, end to end",
 f"Query {R['query_id']}, held out of the index: top 3 of {n_img - 1} photos.",
 '<div class="res"><div class="card q"><h3>QUERY</h3>' + PHOTO
 + "</div>" + "".join(res_card(i + 1, r) for i, r in enumerate(ex)) + "</div>"
 '<p class="note" style="margin-top:14px">Score: calibrated cosine in [0, 1]. Chips: tags query and '
 f"result share. #1 is flagged near-duplicate (cosine &gt; {NEAR_DUP:.2f}).</p>",
 "SCORE + REASON, NOT JUST A LIST OF IDS", ""))

bf = {r["n"]: r for r in R["brute_force"]}
ivf = R["ivf"]
best = next(r for r in ivf["rows"] if r["recall@5"] >= 0.9)
S.append(("SEARCH", "Why vector indexes are fast",
 "Brute force compares the query with every vector. FAISS-style indexes skip most of them.",
 '<div class="cols" style="grid-template-columns:1fr 1.45fr;gap:3%;align-items:center"><div><ul>'
 "<li><b>Brute force:</b> N × d multiply-adds per query. Exact; cost grows with N.</li>"
 "<li><b>IVF:</b> k-means cells; compare with the centres, then search only the nearest few.</li>"
 "<li><b>HNSW</b> (neighbour graph) and <b>PQ</b> (compressed vectors) are the other "
 "two tricks. The price: a little <b>recall</b>.</li>"
 "</ul></div>" + ivf_diagram() + "</div>"
 f'<p class="note measured">Measured here: brute force takes {bf[1_000]["ms"] * 1000:.0f} µs '
 f"for 1k vectors and {bf[1_000_000]['ms']:.0f} ms (and {bf[1_000_000]['mb'] / 1000:.0f} GB) "
 f"for 1M, linear in N. On our {ivf['n']} photos, IVF looking in {best['nprobe']} of "
 f"{ivf['nlist']} cells compares {best['share_compared']:.0%} of the vectors and keeps "
 f"{best['recall@5']:.0%} of the true top 5.</p>",
 "FAISS · SCANN · VECTOR DBs (QDRANT, MILVUS, PGVECTOR) ALL BUILD ON THESE", ""))

# ----------------------------------------------------------------------------- clustering
sizes = sorted(c["size"] for c in cl["clusters"])
S.append(("CLUSTERING", "How image clustering works",
 "k-means on the same embeddings: images that sit close together form a group.",
 '<div class="cols" style="grid-template-columns:1fr 1.5fr;gap:3%;align-items:center"><div><ul>'
 f"<li>{cl['n_images']} photos → <b>{cl['k']} clusters</b>, "
 f"{sizes[0]} to {sizes[-1]} images each.</li>"
 "<li>Each dot is a photo; the map squeezes 512 dimensions into 2 (t-SNE).</li>"
 "<li>A new image joins its nearest neighbours’ cluster, or is flagged as an <b>outlier</b>.</li>"
 "<li>Clusters follow what the model sees, not your product taxonomy.</li>"
 "</ul></div>" + cluster_map() + "</div>",
 "SAME VECTORS, NO LABELS", ""))

S.append(("CLUSTERING", "Clustering, step by step",
 "Once per folder: embed, choose K, cluster, name. Then each new image joins a cluster or is "
 "an outlier.",
 cluster_pipeline(list(K_RANGE), N_SEEDS, MIN_ARI, TOP_M),
 "PREPROCESS ONCE · ASSIGN PER IMAGE", ""))

S.append(("LABELLING", "Labels with no training",
 "Zero-shot: describe the task in words; the model does it with no labelled examples.",
 '<div class="cols" style="gap:3%"><div class="card"><h3>CLIP · IMAGE AND TEXT IN ONE SPACE</h3>'
 f'<div style="display:grid;grid-template-columns:.42fr 1fr;gap:4%;align-items:center">'
 f'<div class="q">{PHOTO.replace("<img", "<img style=width:100%;background:#fff;border-radius:8px")}'
 f"</div>{zero_shot_bars()}</div>"
 f'<p class="note">CLIP’s top guess: “{zs["garment"][0][0]}” ({zs["garment"][0][1]:.2f}); '
 f"“{zs['garment'][1][0]}” is a close second ({zs['garment'][1][1]:.2f}). "
 "Fast, local, free, but you supply the labels and it can be wrong.</p></div>"
 '<div class="card"><h3>VISION-LANGUAGE MODEL · GEMINI, GPT, CLAUDE, QWEN-VL</h3>'
 "<pre>prompt: “Describe this product. Reply as JSON\n"
 "         with garment, colour, pattern.”\n\n"
 '{"garment": "…", "colour": "…",\n "pattern": "…", "notes": "…"}</pre>'
 '<p class="note">Open vocabulary: it can say things you never listed. Slower, paid per image, '
 "and sometimes confidently wrong.</p></div></div>",
 "PROMPT INSTEAD OF TRAIN", ""))

le = cl["lift_example"]
(m_name, m_in, m_all), (l_name, l_in, l_all) = le["rows"]
S.append(("LABELLING", "Let a model name the clusters",
 "k-means only returns cluster numbers (0, 1, 2 …). A person needs words.",
 '<div class="cols vis2"><div>' + lift_chart()
 + '<p class="note" style="margin-top:10px">How to read it: CLIP gives every photo a probability '
 f"for each garment word. Averaged over this cluster, <b>{m_name}</b> wins ({m_in:.2f} vs "
 f"{l_in:.2f}). But {l_name} is {l_in / l_all:.1f}× more common here than in the whole "
 f"dataset ({l_in:.2f} vs {l_all:.2f}), {m_name} only {m_in / m_all:.1f}×. "
 f"<b>Lift</b> (cluster average minus dataset average) picks {l_name}: what makes this "
 "cluster <i>different</i>. Mean and lift agree in "
 f"{sum(a == b for _, a, b in cl['mean_vs_lift'])} of {cl['k']} clusters.</p></div>"
 '<div><ol class="steps">'
 "<li><b>Default, free:</b> name each cluster from the CLIP tags with the highest lift "
 "(garment, colour, pattern). No extra model, no API key.</li>"
 f"<li><b>Optional:</b> <code>vsim llm-labels</code> sends the {N_PER_CLUSTER} most typical "
 "photos of each cluster (closest to its centre) to an LLM, which writes a short name.</li>"
 "<li><b>Always:</b> a person looks at a few photos per cluster and checks the name. "
 "Both methods can be confidently wrong.</li></ol>"
 '<div class="flow"><span class="b">cluster</span><span class="a">→</span>'
 f'<span class="b">{N_PER_CLUSTER} typical photos</span><span class="a">→</span>'
 '<span class="b hi">name</span><span class="a">→</span>'
 '<span class="b hi">a person checks</span></div></div></div>',
 "CLUSTER → SAMPLE → NAME → VERIFY", ""))

# ----------------------------------------------------------------------------- experiments
aug = clip["aug_recall@1"]
S.append(("EXPERIMENTS", "How do we know it works?",
 "No labels, so build tests whose right answer we already know.",
 '<div class="big3">'
 f'<div class="card"><div class="n">{clip["precision"]["type@5"]:.2f}</div><h3>RELEVANCE</h3>'
 "<p>Search with each photo. Of its top 5 results, what share is the same product type "
 f"(e.g. T-shirt)? {clip['precision']['type@5']:.2f} ≈ "
 f"{5 * clip['precision']['type@5']:.1f} of 5. H&amp;M’s labels are used only to "
 "<i>grade</i>.</p></div>"
 f'<div class="card"><div class="n">{aug["mirror"]:.0%} · {aug["JPEG q10"]:.0%}</div>'
 "<h3>ROBUSTNESS</h3><p>Mirror a photo, or save it as a very low-quality JPEG, and search "
 "with the copy. The right answer is the original: how often is it #1?</p></div>"
 f'<div class="card"><div class="n">{clip["banner_trap"]["banner_wins"]:.0%}</div>'
 "<h3>FAILURE HUNTING</h3><p>Put the same SALE banner on the query and on an unrelated "
 "photo. How often does the stranger win? Lower is better.</p></div></div>"
 '<p class="note" style="margin-top:18px">The trick: no one labelled “similar”, so we create '
 "cases with a known answer (same type, edited copy, planted trap). Code: "
 "<code>experiments/eval_search.py</code> · results in <code>experiments/results/</code></p>",
 "MEASURE ON YOUR OWN DATA", "section"))

S.append(("EXPERIMENTS", "Which model?",
 "You do not train these: download a pretrained model. Then measure which one fits.",
 "<table class=fam><tr><th>family</th><th>trained on</th><th>tends to capture</th></tr>"
 "<tr><td><b>CNNs</b> (ResNet, EfficientNet)</td><td>labelled ImageNet classes</td>"
 "<td>object category; the classic baseline</td></tr>"
 "<tr><td><b>CLIP / SigLIP</b></td><td>hundreds of millions of image–caption pairs</td>"
 "<td>things you can name in words: colour, style, even text in the image</td></tr>"
 "<tr><td><b>DINOv2 / DINOv3</b></td><td>images only, self-supervised</td>"
 "<td>shape and visual structure; strong for near-duplicates</td></tr></table>"
 + VIS + f"<ul><li>DINOv2 finds the same <b>product type</b> more often "
 f"({dino['precision']['type@5']:.2f} vs {clip['precision']['type@5']:.2f}).</li>"
 f"<li>CLIP finds the same <b>colour</b> more often "
 f"({clip['precision']['colour@5']:.2f} vs {dino['precision']['colour@5']:.2f}).</li>"
 "<li>Neither is “better”: which similarity you need is a product decision. "
 "vsim defaults to CLIP, which also gives text tags.</li></ul></div>"
 + model_bars() + "</div>",
 "THE MODEL DEFINES “SIMILAR”", ""))

S.append(("EXPERIMENTS", "The banner trap",
 "CLIP learned from captions, so it reads text. A shop banner can outweigh the product.",
 '<div class="cols vis2"><div>' + banner_cards() + "</div><div>" + banner_trap()
 + f'<p class="note" style="margin-top:10px">Masking text first (OCR + inpainting) cuts it from '
 f"{clip['banner_trap']['banner_wins']:.0%} to {mask['banner_trap']['banner_wins']:.0%}, but "
 f"indexing gets about {mask['embed_s'] / clip['embed_s']:.0f}× slower. DINOv2 does not read text."
 "</p></div></div>",
 "FIND THE FAILURE BEFORE THE USER DOES", ""))

S.append(("EXPERIMENTS", "How many clusters?",
 "There is no true K. vsim picks the K that random seeds agree on most.",
 VIS + "<ul><li>k-means starts from random centres. Run it 5 times with different random "
 "starts (seeds): if the groups are real, every run finds the same ones.</li>"
 "<li><b>ARI</b> scores how much two runs agree: for every pair of photos, do both runs "
 "keep them together (or apart)? 1 = identical runs, 0 = no better than chance.</li>"
 "<li>Among K with ARI ≥ 0.8, take the best silhouette; if none reaches 0.8, "
 "take the most stable K.</li>"
 f"<li>Here: <b>K = {cl['k']}</b>. Real photos rarely form clean groups.</li></ul></div>"
 + k_stability() + "</div>",
 "STABLE BEATS “OPTIMAL”", ""))

# ----------------------------------------------------------------------------- close
S.append(("TAKE-HOME", "What makes a good take-home",
 "What reviewers look for in a project like this, beyond the model.",
 '<div class="cols" style="grid-template-columns:1fr 1fr 1fr;gap:3%">'
 '<div class="card"><h3>IT RUNS</h3><ul><li>one command to install, one to run</li>'
 "<li>tests that pass offline</li><li>a README a stranger can follow</li></ul></div>"
 '<div class="card"><h3>IT IS MEASURED</h3><ul><li>a number for “does it work?”</li>'
 "<li>a baseline to compare with</li><li>failures you found yourself</li></ul></div>"
 '<div class="card"><h3>IT IS EXPLAINED</h3><ul><li>decisions and their trade-offs</li>'
 "<li>what you would do with more time</li><li>small, readable code over clever code</li>"
 "</ul></div></div>",
 "SHOW HOW YOU THINK, NOT ONLY WHAT YOU BUILT", ""))

S.append(("TAKEAWAYS", "Pretrained vectors go a long way",
 "Search, clustering and labelling, with no training and no labels.",
 "<ul><li><b>Embeddings</b> turn images into vectors; similarity becomes a distance.</li>"
 "<li>The <b>model</b> decides what “similar” means. Measure it on your own data.</li>"
 "<li><b>Brute force</b> first; a vector index when the catalogue gets big.</li>"
 "<li><b>Zero-shot</b> and <b>vision-language</b> models label without training. Check them.</li>"
 "<li>Try it: <code>github.com/stamtron/aueb-visual-similarity-engine</code> · "
 "<a href='https://stamtron.github.io'>stamtron.github.io</a></li></ul>",
 "THANK YOU · QUESTIONS?", ""))

n = len(S)
src = DECK.read_text()
out = [src[:src.index('<div class="toolbar"')].rstrip() + '\n',
       f'<div class="toolbar"><button id="prev">←</button><span class="counter" id="counter">'
       f'01 / {n:02d}</span><button id="next">→</button>'
       '<button onclick="window.print()">Print / Save PDF</button></div>\n<main class="deck">']
for i, (eb, t, sub, body, tag, cls) in enumerate(S):
    out.append(f'''    <section class="slide {cls}" data-index="{i}">
      <div class="eyebrow">{eb}</div>
      <h1>{t}</h1>
      <p class="subtitle">{sub}</p>
      {body}
      <div class="tag">{tag}</div>
      <div class="foot"><span>{FOOT}</span><span>{i+1:02d} / {n:02d}</span></div>
    </section>''')
out.append('</main>\n' + src[src.index('<script>'):])
DECK.write_text('\n'.join(out))
print(n, 'slides')
