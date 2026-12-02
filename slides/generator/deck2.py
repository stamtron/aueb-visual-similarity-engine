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
    embedding_space,
    ivf_bars,
    ivf_diagram,
    k_stability,
    lift_chart,
    model_bars,
    scaling_bars,
    zero_shot_bars,
)
from charts import DECK as R

DECK = Path(__file__).parents[1] / "vsim_interview_example.html"
FOOT = ("AUEB · MSc Data Science · seeing with vectors · "
        "<a href='https://stamtron.github.io'>stamtron.github.io</a>")
PHOTO = ('<img src="figures/hm_611584005.jpg" alt="H&amp;M product photo {}">'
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
          "defect inspection", "medical “similar cases”"]),
 "ONE IDEA BEHIND ALL THREE: EMBEDDINGS", ""))

S.append(("THE IDEA", "What is an embedding?",
 "A list of numbers that describes an image. Similar images get nearby lists.",
 f'<div class="flow"><span class="b pic">{PHOTO}</span><span class="a">→</span>'
 '<span class="b hi">pretrained model</span><span class="a">→</span>'
 f'<span class="b">[{zs["embedding_head"][0]:.2f}, {zs["embedding_head"][1]:.2f}, …]<br>'
 f'{zs["dim"]} numbers</span><span class="a">→</span><span class="b">a point in space</span></div>'
 + VIS + "<ul><li>Pixels are a poor way to compare: a darker photo has different pixels, same content.</li>"
 "<li>The model puts images where <b>distance means difference in meaning</b>.</li>"
 "<li>Similarity = <b>cosine</b> of the angle between two vectors.</li></ul></div>"
 + embedding_space() + "</div>",
 "ONE VECTOR PER IMAGE · CLOSE = SIMILAR", ""))

S.append(("THE IDEA", "Where embeddings come from",
 "You do not train these. You download a pretrained model and use its output.",
 "<table><tr><th>family</th><th>trained on</th><th>tends to capture</th></tr>"
 "<tr><td><b>CNNs</b> (ResNet, EfficientNet)</td><td>labelled ImageNet classes</td>"
 "<td>object category; the classic baseline</td></tr>"
 "<tr><td><b>CLIP / SigLIP</b></td><td>hundreds of millions of image–caption pairs</td>"
 "<td>things you can name in words: colour, style, even text in the image</td></tr>"
 "<tr><td><b>DINOv2 / DINOv3</b></td><td>images only, self-supervised</td>"
 "<td>shape and visual structure; strong for near-duplicates</td></tr></table>"
 '<p class="note">Which one is better for H&amp;M? That is an experiment, at the end of the deck.</p>',
 "PICK THE MODEL FOR THE SIMILARITY YOU NEED", ""))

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
    shared = r["why"].split(";")[0]
    why = shared.split("both: ", 1)[-1].split(", ") if "both:" in shared else [shared]
    return (f'<div class="card"><h3>#{i}</h3><span class="id">{r["id"]}</span>'
            f'<span class="sc">{r["score"]:.2f}</span>'
            f'<span class="bar"><i style="width:{100 * r["score"]:.0f}%"></i></span>'
            f'<span class="note">both:</span>{chips(why)}</div>')


S.append(("SEARCH", "A real search, end to end",
 f"Photo {R['query_id']} was left out of the index, then used as the query. Top 3 of {n_img - 1}.",
 '<div class="res"><div class="card q"><h3>QUERY</h3>' + PHOTO
 + "</div>" + "".join(res_card(i + 1, r) for i, r in enumerate(ex)) + "</div>"
 '<p class="note" style="margin-top:14px">Score: calibrated cosine in [0, 1]. Reason: the zero-shot '
 "tags the query and the result share. Reasons also expose mistakes: the tagger calls this plain "
 "studio photo a “sale banner”, which is why result #2 “shares” one.</p>",
 "SCORE + REASON, NOT JUST A LIST OF IDS", ""))

bf = {r["n"]: r for r in R["brute_force"]}
S.append(("SEARCH", "Why vector indexes are fast",
 "Brute force compares the query with every vector. FAISS-style indexes skip most of them.",
 '<div class="cols" style="grid-template-columns:1fr 1.45fr;gap:3%;align-items:center"><div><ul>'
 "<li><b>Brute force:</b> N × d multiply-adds per query. Exact; cost grows with N.</li>"
 "<li><b>IVF:</b> k-means cells; compare with the centres, then search only the nearest few.</li>"
 "<li><b>HNSW:</b> a neighbour graph; hop towards the query in ~log N steps.</li>"
 "<li><b>PQ:</b> compress each vector (2 KB → 64 bytes) so more fits in RAM.</li>"
 "<li>The price: a little <b>recall</b>.</li>"
 "</ul></div>" + ivf_diagram() + "</div>",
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

S.append(("LABELLING", "Labels with no training",
 "Zero-shot: describe the task in words; the model does it with no labelled examples.",
 '<div class="cols" style="gap:3%"><div class="card"><h3>CLIP · IMAGE AND TEXT IN ONE SPACE</h3>'
 f'<div style="display:grid;grid-template-columns:.42fr 1fr;gap:4%;align-items:center">'
 f'<div class="q">{PHOTO.replace("<img", "<img style=width:100%;background:#fff;border-radius:8px")}'
 f"</div>{zero_shot_bars()}</div>"
 f'<p class="note">CLIP’s top guess: “{zs["garment"][0][0]}” ({zs["garment"][0][1]:.2f}); '
 "a person would say top. "
 "Fast, local, free, but you supply the labels and it can be wrong.</p></div>"
 '<div class="card"><h3>VISION-LANGUAGE MODEL · GEMINI, GPT, CLAUDE, QWEN-VL</h3>'
 "<pre>prompt: “Describe this product. Reply as JSON\n"
 "         with garment, colour, pattern.”\n\n"
 '{"garment": "…", "colour": "…",\n "pattern": "…", "notes": "…"}</pre>'
 '<p class="note">Open vocabulary: it can say things you never listed. Slower, paid per image, '
 "and sometimes confidently wrong.</p></div></div>",
 "PROMPT INSTEAD OF TRAIN", ""))

S.append(("LABELLING", "Let a model name the clusters",
 "Clusters are only useful once a person can read them.",
 '<div class="cols vis2"><div>' + lift_chart()
 + '<p class="note" style="margin-top:10px">Garments are named by <b>lift</b> = cluster average minus '
 "dataset average: what makes the cluster different, not what is common everywhere. Mean and "
 f"lift agree in {sum(a == b for _, a, b in cl['mean_vs_lift'])} of {cl['k']} clusters; "
 "this is the one where they do not.</p></div>"
 '<div><div class="flow"><span class="b">cluster</span><span class="a">→</span>'
 '<span class="b">8–10 sample photos</span><span class="a">→</span>'
 '<span class="b hi">LLM names it</span><span class="a">→</span>'
 '<span class="b hi">a person checks</span></div>'
 "<ul><li>vsim does the left side with CLIP tags, and the LLM version as an option.</li>"
 "<li>Always review a sample of the LLM’s names before you trust them.</li></ul></div></div>",
 "CLUSTER → SAMPLE → NAME → VERIFY", ""))

# ----------------------------------------------------------------------------- experiments
aug = clip["aug_recall@1"]
S.append(("EXPERIMENTS", "How do we know it works?",
 f"No labels to train on, but we can still measure. Every number here is re-run on the {n_img} photos.",
 '<div class="big3">'
 f'<div class="card"><div class="n">{clip["precision"]["type@5"]:.2f}</div><h3>RELEVANCE</h3>'
 "<p>Of the top 5 results, the share that is the same product type (CLIP). "
 "Uses H&amp;M’s labels only to <i>score</i>.</p></div>"
 f'<div class="card"><div class="n">{aug["mirror"]:.0%} · {aug["JPEG q10"]:.0%}</div>'
 "<h3>ROBUSTNESS</h3><p>Edit a photo (mirror, heavy JPEG): does search still find the original "
 "first?</p></div>"
 f'<div class="card"><div class="n">{clip["banner_trap"]["banner_wins"]:.0%}</div>'
 "<h3>FAILURE HUNTING</h3><p>Add a SALE banner: how often does a stranger with the same banner win?"
 "</p></div></div>"
 '<p class="note" style="margin-top:18px">Code: <code>experiments/eval_search.py</code>, '
 "<code>experiments/deck_numbers.py</code> · results in <code>experiments/results/</code></p>",
 "MEASURE ON YOUR OWN DATA", "section"))

S.append(("EXPERIMENTS", "Which model?",
 "Same photos, same search code, only the model changes.",
 VIS + f"<ul><li>DINOv2 finds the same <b>product type</b> more often "
 f"({dino['precision']['type@5']:.2f} vs {clip['precision']['type@5']:.2f}).</li>"
 f"<li>CLIP finds the same <b>colour</b> more often "
 f"({clip['precision']['colour@5']:.2f} vs {dino['precision']['colour@5']:.2f}).</li>"
 "<li>Neither is “better”. Which similarity you need is a product decision.</li>"
 "<li>vsim defaults to CLIP: it also gives the text tags for reasons and names.</li></ul></div>"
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
 VIS + "<ul><li>Run k-means with 5 seeds for each K and compare the results (ARI: 1 = identical).</li>"
 "<li>Take the smallest K above 0.8; if none reaches it, the most stable K.</li>"
 f"<li>Here: <b>K = {cl['k']}</b>. Real photos rarely form clean groups.</li></ul></div>"
 + k_stability() + "</div>",
 "STABLE BEATS “OPTIMAL”", ""))

ivf = R["ivf"]
best = next(r for r in ivf["rows"] if r["recall@5"] >= 0.9)
S.append(("EXPERIMENTS", "When do you need an index?",
 "Measured on this laptop. Brute force grows linearly with the catalogue.",
 '<div class="cols vis2"><div>' + scaling_bars() + "</div><div>" + ivf_bars() + "</div></div>"
 f'<p class="note" style="margin-top:12px">At {ivf["n"]} images brute force is plenty. '
 f"IVF looking in {best['nprobe']} of {ivf['nlist']} cells compares "
 f"{best['share_compared']:.0%} of the vectors and keeps {best['recall@5']:.0%} of the true top 5. "
 f"At a million vectors, brute force takes {bf[1_000_000]['ms']:.0f} ms and "
 f"{bf[1_000_000]['mb'] / 1000:.0f} GB of RAM per copy: that is when an index pays off.</p>",
 "BRUTE FORCE FIRST, INDEX WHEN N DEMANDS IT", ""))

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
