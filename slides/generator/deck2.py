"""Build deck 2 (slides/vsim_interview_example.html) from the slide list below.

Usage, from the repo root:
    python slides/generator/deck2.py

The CSS and the navigation script are kept in the HTML itself; this script only rewrites the
slides between them. Edit the CSS in the HTML, edit the content here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from charts import banner_trap, embedding_space, k_stability, model_bars

DECK = Path(__file__).parents[1] / "vsim_interview_example.html"
FOOT = "AUEB · MSc Data Science · seeing with vectors · <a href='https://stamtron.github.io'>stamtron.github.io</a>"

VIS = '<div class="cols vis"><div>'
S = []  # (eyebrow, title, subtitle, body, tag, cls)

S.append(("AUEB · MSc in Data Science · Deck 2", "Seeing with vectors",
 "Image embeddings, similarity search, clustering, and models that understand images without training",
 "<ul><li>Worked example: <b>vsim</b>, a small visual similarity engine on 998 H&amp;M product photos, running on a laptop CPU.</li>"
 "<li>Code: github.com/stamtron/aueb-visual-similarity-engine · Me: <a href='https://stamtron.github.io'>stamtron.github.io</a></li></ul>",
 "EMBED  /  SEARCH  /  CLUSTER  /  LABEL", "cover"))

S.append(("01 · WHY THIS MATTERS", "Find and organise images",
 "People can often show what they want but not describe it, and most image collections have no labels.",
 '<div class="cols"><div class="card"><h3>IMAGE RETRIEVAL · “FIND MORE LIKE THIS”</h3><ul>'
 "<li><b>Visual shopping:</b> photograph a jacket, find it or similar ones (Google Lens, Pinterest Lens).</li>"
 "<li><b>“More like this”:</b> similar-item rails when a product is out of stock.</li>"
 "<li><b>Duplicates, trust &amp; safety:</b> reused or stolen photos, known harmful or copyrighted images.</li>"
 "<li><b>Medicine, manufacturing:</b> “show me past cases or defects like this one”.</li></ul></div>"
 '<div class="card"><h3>CLUSTERING · “WHAT IS IN HERE?”</h3><ul>'
 "<li><b>Catalogue taxonomy:</b> sort 50,000 supplier photos with missing categories.</li>"
 "<li><b>Faster labelling:</b> label one cluster at a time, not one image at a time.</li>"
 "<li><b>Data quality:</b> spot junk and duplicates before training a model.</li>"
 "<li><b>Inspection:</b> group drone or hull images by defect type; flag new outliers.</li></ul></div></div>",
 "BOTH RUN ON THE SAME IDEA: EMBEDDINGS", ""))

S.append(("02 · THE PROBLEMS WE SOLVE", "Three tasks, one folder of images",
 "No labels, no GPU. The worked example, vsim, does all three on a laptop.",
 '<div class="cols" style="grid-template-columns:1fr 1fr 1fr;gap:3%"><div class="card"><h3>1 · FIND SIMILAR IMAGES</h3><ul>'
 "<li><b>In:</b> a query image (a path or a URL).</li>"
 "<li><b>Out:</b> the K most similar images, each with a <b>score in [0, 1]</b> and an <b>explanation</b>.</li>"
 "<li><code>0.72 · both: dress, blue, floral</code></li></ul></div>"
 '<div class="card"><h3>2 · ASSIGN A NEW IMAGE</h3><ul>'
 "<li><b>In:</b> a new image and a clustered folder.</li>"
 "<li><b>Out:</b> the cluster it belongs to, or <b>outlier</b> if it looks like nothing in the folder.</li>"
 "<li>Same image twice → same answer.</li></ul></div>"
 '<div class="card"><h3>3 · LABEL THE CLUSTERS</h3><ul>'
 "<li><b>In:</b> groups found without labels.</li>"
 "<li><b>Out:</b> a name a person can read.</li>"
 "<li><code>studio product photo: sneakers</code></li></ul></div></div>",
 "SEARCH · ASSIGN OR FLAG · NAME", ""))

S.append(("03 · THE CORE IDEA", "What is an embedding?",
 "A list of numbers that describes an image. Similar images get nearby lists.",
 '<div class="flow"><span class="b pic"><img src="figures/hm_611584005.jpg" alt="H&amp;M product photo: a floral top"></span><span class="a">→</span><span class="b hi">pretrained model</span>'
 '<span class="a">→</span><span class="b">[0.12, −0.40, …, 0.07]<br>512 numbers</span><span class="a">→</span>'
 '<span class="b">a point in space</span></div>'
 + VIS + "<ul><li>Pixels are a poor way to compare images. A shifted or darker photo has very different pixels but the same content.</li>"
 "<li>The model maps each image to a point where <b>distance means difference in meaning</b>: two red dresses land close together, far from a pair of sneakers.</li>"
 "<li>Similarity = <b>cosine</b> of the angle between two vectors. Once the images are embedded, comparing them is just maths.</li></ul></div>" + embedding_space() + "</div>",
 "ONE VECTOR PER IMAGE · CLOSE = SIMILAR", ""))

S.append(("04 · WHERE EMBEDDINGS COME FROM", "Models for image embeddings",
 "You do not train these. You download a pretrained model and use its output.",
 "<table><tr><th>family</th><th>trained on</th><th>tends to capture</th></tr>"
 "<tr><td><b>CNNs</b> (ResNet, EfficientNet)</td><td>labelled ImageNet classes</td><td>object category; the classic baseline</td></tr>"
 "<tr><td><b>CLIP / SigLIP</b></td><td>hundreds of millions of image–caption pairs</td><td>concepts you can name in words: colour, style, even text in the image</td></tr>"
 "<tr><td><b>DINOv2 / DINOv3</b></td><td>images only, self-supervised</td><td>shape and visual structure; strong for near-duplicates</td></tr></table>"
 + VIS + "<ul><li>On H&amp;M, DINOv2 finds the same <b>product type</b> more often (P@5 0.62 vs 0.55), and CLIP finds the same <b>colour</b> more often (0.22 vs 0.15).</li>"
 "<li>Neither one is “better”. Which kind of similarity you need is a product decision.</li></ul></div>" + model_bars() + "</div>",
 "PICK THE MODEL FOR THE SIMILARITY YOU NEED", ""))

S.append(("05 · IMAGE RETRIEVAL", "How image search works",
 "Embed the catalogue once. At query time, embed the query and return its nearest vectors.",
 '<div class="flow"><span class="b">catalogue</span><span class="a">→</span><span class="b hi">embed</span><span class="a">→</span>'
 '<span class="b">index</span><span class="a">←</span><span class="b">nearest K</span><span class="a">←</span>'
 '<span class="b hi">embed</span><span class="a">←</span><span class="b">query image</span></div>'
 "<ul><li>In vsim, embedding 998 images takes about 8 s on a laptop. A query is one matrix product: <b>microseconds</b>.</li>"
 "<li>Up to ~10⁵ images, brute force is enough. Beyond that, use an approximate nearest-neighbour index (FAISS, a vector DB).</li>"
 "<li>Index and query must go through <b>the same</b> preprocessing, or results drift quietly (train/serve skew).</li>"
 "<li>Raw cosine is not a user-facing score: vsim calibrates it against the catalogue and flags out-of-distribution queries.</li></ul>",
 "QUERY → RANKED, SCORED RESULTS", ""))

S.append(("06 · CLUSTERING", "How image clustering works",
 "Run k-means on the same embeddings: images that sit close together form a group.",
 VIS + "<ul><li><b>How many clusters?</b> Silhouette is flat on real photos (0.11–0.15). vsim picks K by <b>stability</b>: do different random seeds give the same clusters?</li>"
 "<li><b>New images:</b> join the cluster of their nearest neighbours, or get flagged as an <b>outlier</b>.</li>"
 "<li><b>Finding:</b> 20 H&amp;M product types do not form 20 clean groups. The clusters follow what the model sees, not your taxonomy.</li></ul></div>" + k_stability() + "</div>",
 "STABLE CLUSTERS · READABLE NAMES · OUTLIERS FLAGGED", ""))

S.append(("07 · NO TRAINING NEEDED", "Models that understand images out of the box",
 "Zero-shot: you describe the task in words, and the model does it without any labelled examples.",
 '<div class="cols"><div class="card"><h3>IMAGE + TEXT IN ONE SPACE</h3><ul>'
 "<li><b>CLIP / SigLIP:</b> embed the image and phrases like “a floral dress”; the closest phrase wins.</li>"
 "<li>Cheap and fast, runs locally, but you must provide the list of labels.</li>"
 "<li>Relatives: OWL-ViT / Grounding DINO find objects; SAM segments them.</li></ul></div>"
 '<div class="card"><h3>VISION-LANGUAGE MODELS (LLMs)</h3><ul>'
 "<li><b>GPT, Claude, Gemini</b>; open models such as Qwen-VL and LLaVA.</li>"
 "<li>Free-form: describe, caption, answer questions, return JSON.</li>"
 "<li>Much more flexible, but slower, paid per image, and can be confidently wrong.</li></ul></div></div>",
 "PROMPT INSTEAD OF TRAIN", ""))

S.append(("08 · LABELLING UNLABELLED IMAGES", "Let a model name the clusters",
 "Clusters are only useful once a person can read them.",
 '<div class="cols"><div class="card"><h3>WHAT VSIM DOES · CLIP TAGS</h3><ul>'
 "<li>A fixed vocabulary: format, garment, colour, pattern.</li>"
 "<li>Name each cluster by the tags with the biggest <b>lift</b>: cluster average minus dataset average.</li>"
 "<li>Without lift, “dress” names every cluster.</li>"
 "<li>e.g. <code>studio product photo: sneakers</code></li></ul></div>"
 '<div class="card"><h3>THE LLM VERSION</h3><ul>'
 "<li>Send 8–10 images from each cluster to a vision-language model and ask for a short name plus attributes, as JSON.</li>"
 "<li>Open vocabulary: it can name things you did not think of.</li>"
 "<li><b>Always check it:</b> have a person review a sample of its labels before you trust them.</li></ul></div></div>",
 "CLUSTER → SAMPLE → NAME → VERIFY", ""))

S.append(("09 · EXPLAINING SIMILARITY", "Why did this match?",
 "A score alone is not enough. Users and reviewers ask why.",
 "<pre>611584005  0.715  both: close-up of a product, dress, blue, floral\n"
 "707363002  0.602  both: studio product photo, floral\n"
 "569523002  0.523  both: studio product photo, close-up of a product, floral</pre>"
 + VIS + "<ul><li>Real vsim output for a dress that was not in the index: the tags the query and each result share.</li>"
 "<li>A vision-language model can go further: “both are knee-length blue dresses with a small floral print”.</li>"
 "<li>Explanations also reveal failures. CLIP <b>reads text</b>: add a “SALE −50%” banner and a stranger with the same banner beats the real match in 10% of queries (DINOv2: 0%).</li></ul></div>" + banner_trap() + "</div>",
 "EXPLANATIONS ARE A DEBUGGING TOOL", ""))

S.append(("10 · TAKEAWAYS", "Pretrained vectors go a long way",
 "Search, clustering and labelling, with no training and no labels.",
 "<ul><li><b>Embeddings</b> turn images into vectors, so that similarity becomes a distance.</li>"
 "<li>The <b>model</b> decides what “similar” means. Measure it on your own data.</li>"
 "<li><b>Search</b> and <b>clustering</b> both use the same vectors; brute force is enough for a long time.</li>"
 "<li><b>Zero-shot models</b> and <b>vision-language models</b> label and explain without training, but check their output.</li>"
 "<li>Try it: <code>github.com/stamtron/aueb-visual-similarity-engine</code> → <code>docs/getting-started.md</code> · More: <a href='https://stamtron.github.io'>stamtron.github.io</a></li></ul>",
 "THANK YOU · QUESTIONS?", ""))

n = len(S)
src = DECK.read_text()
out = [src[:src.index('<div class="toolbar"')].rstrip() + '\n', f'<div class="toolbar"><button id="prev">←</button><span class="counter" id="counter">01 / {n:02d}</span>'
       '<button id="next">→</button><button onclick="window.print()">Print / Save PDF</button></div>\n<main class="deck">']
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
