# vsim: a small visual similarity engine

**Point it at a folder of images. Find look-alikes, and get named clusters, on a laptop CPU.**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
![CPU only](https://img.shields.io/badge/GPU-not%20needed-555)
![no vector DB](https://img.shields.io/badge/vector%20DB-not%20needed-555)
![License: MIT](https://img.shields.io/badge/license-MIT-555)

This is the worked take-home example for the AUEB MSc Data Science careers lecture. There are
two decks: career options ([HTML](slides/aueb_data_science_careers.html),
[PDF](slides/aueb_data_science_careers.pdf)) and image embeddings
([HTML](slides/vsim_interview_example.html), [PDF](slides/vsim_interview_example.pdf)), which
covers embeddings, similarity search, clustering and zero-shot labelling, using this repo as
the example. It is small enough to read in an
evening, and every design claim is backed by an experiment you can re-run.

## 1. Set up

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). uv installs
Python 3.12 and every library for you. **New to the terminal, or on Windows?** Follow
[docs/getting-started.md](docs/getting-started.md): it goes step by step, from installing
VS Code to your first search.

```bash
git clone https://github.com/stamtron/aueb-visual-similarity-engine.git
cd aueb-visual-similarity-engine
uv sync --extra data      # the engine plus the dataset download tools
uv run pytest -q          # ~2 s, no downloads: if this passes, the setup works
```

`uv sync` installs from public PyPI, so it works on macOS with Apple Silicon (M1 or newer),
Linux (Ubuntu and others) and Windows. Intel Macs are not supported: current PyTorch has no
build for them. On Linux the first sync is large (a few GB), because PyTorch from PyPI ships
with its GPU libraries even though vsim only uses the CPU.

## 2. Get the data

The reference dataset is a 1,000-image sample of the
[H&M catalogue on Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations):
20 product types × 50 products. It needs a free Kaggle account.

1. **Kaggle API token.** On kaggle.com: *Settings → API → Create New Token* and copy the
   token (it starts with `KGAT_`). The simplest way to use it is to export it in the terminal
   you will run the download from:

   ```bash
   export KAGGLE_API_TOKEN=KGAT_...your token...      # Windows PowerShell: $env:KAGGLE_API_TOKEN="KGAT_..."
   ```

   This lasts until you close that terminal. To keep it, save the token as
   `~/.kaggle/access_token` instead (Windows: `%USERPROFILE%\.kaggle\access_token`).
   A token is a password: never commit it.
2. **Accept the competition rules** once, in the browser:
   <https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules>.
   Without this, every download fails with `403 Forbidden`.
3. **Download the sample** (15–30 min; if it stops, run it again and it resumes):

   ```bash
   uv run python scripts/download_hm.py
   ```

You get `data/images/<article_id>.jpg` (512 px max) plus `data/labels.csv`, which is used
only for evaluation. The images are not redistributable, so `data/` is gitignored.

**No Kaggle account?** This downloads a smaller-image fashion dataset from Hugging Face,
in a few seconds:

```bash
uvx --from huggingface_hub hf download ashraq/fashion-product-images-small --repo-type dataset --local-dir data/raw/fashion-small
uv run python scripts/download_fashion.py
```

Exact commands for each OS, the script options and the dataset details are in
[docs/data.md](docs/data.md). Any folder of images works: file names become IDs
(`123.jpg` → `123`).

## 3. Run it

```bash
uv run vsim index data/images --out index.npz       # first run downloads CLIP (~350 MB)
uv run vsim search path/to/query.jpg -k 5 --index index.npz

uv run vsim cluster data/images                     # prints a dataset id: ds_...
uv run vsim assign path/to/new.jpg ds_...
```

The full CLI, the Python API and the settings are in [docs/usage.md](docs/usage.md).

## 4. Optional: ask Gemini (an LLM) to name clusters and explain results

The engine names clusters and explains results with a fixed list of CLIP tags: free,
local and instant. A vision-language model such as Gemini can do the same in free text,
with no fixed list. It is slower, needs the internet, costs money per image (Google AI
Studio has a free tier) and can be confidently wrong, so it is an add-on and never
replaces the CLIP output.

1. **Get a key:** sign in at <https://aistudio.google.com/apikey> and click *Create API key*.
2. **Put it in `.env`.** Never put it in code:

   ```bash
   uv sync --extra data --extra llm   # list every extra you use: uv sync removes the rest
   cp .env.example .env        # Windows: copy .env.example .env
   # open .env and paste your key after GEMINI_API_KEY=
   ```

   `.env` is gitignored, so the key stays on your machine. Treat it like a password.
3. **Use it:**

   ```bash
   uv run vsim llm-labels ds_...                                  # one name per cluster, next to the CLIP name
   uv run vsim search path/to/query.jpg -k 5 --index index.npz --llm   # plus one Gemini sentence per result
   ```

`llm-labels` sends only the 5 most typical images of each cluster (the ones closest to the
cluster mean), never the whole cluster: one request per cluster, so 9 clusters means
9 requests and 45 images. You will see one progress line per cluster. Each request times
out after 30 s. The answers are saved to `llm_labels.json` in the dataset folder.

**If Gemini is slow or fails, you still get an answer.** On a timeout, a 503 (busy), a 429
(rate limit), an unknown model or a missing key, vsim prints the reason on stderr and falls
back to what CLIP already produces: the CLIP tag label for that cluster and every later one
(it stops asking, so you never wait 9 timeouts), and the CLIP explanation for each search
result. Each row in `llm_labels.json` says where it came from: `"source": "gemini"` or `"clip"`.

`search --llm` sends the query and its K results in a single request. The model is
`gemini-4-hydrogen` by default; set `GEMINI_MODEL` in `.env` to change it. Model names
change often: `uv run vsim llm-models` lists the ones your key can call. An error 503 means
the model is busy, so try again in a minute.

### Everything from scratch, one command at a time

On a new laptop with Git and uv installed, run these in order. Wait for each one to finish
before you start the next.

```bash
# 1. get the code and install everything (engine, data tools, Gemini)
git clone https://github.com/stamtron/aueb-visual-similarity-engine.git
cd aueb-visual-similarity-engine
uv sync --extra data --extra llm

# 2. check the install (~2 s, no downloads)
uv run pytest -q

# 3. get the images (needs the accepted rules from section 2); paste your own Kaggle token
export KAGGLE_API_TOKEN=KGAT_...your token...
uv run python scripts/download_hm.py

# 4. pick a query image: any file name it prints works below
ls data/images | head -3

# 5. build the search index (first run downloads CLIP, ~350 MB)
uv run vsim index data/images --out index.npz

# 6. search with CLIP only
uv run vsim search data/images/611584005.jpg -k 5 --index index.npz

# 7. cluster the images: the last line it prints is the dataset id, ds_...
uv run vsim cluster data/images

# 8. look at the CLIP cluster names (paste your own ds_... id)
uv run vsim clusters ds_...

# 9. add your Gemini key: copy the template, then paste the key after GEMINI_API_KEY=
cp .env.example .env            # Windows: copy .env.example .env

# 10. check the key works: lists the Gemini models it can call
uv run vsim llm-models

# 11. Gemini names for each cluster (CLIP fallback if Gemini fails)
uv run vsim llm-labels ds_...

# 12. search plus one Gemini sentence per result (CLIP fallback if Gemini fails)
uv run vsim search data/images/611584005.jpg -k 5 --index index.npz --llm
```

If `611584005.jpg` is not in your folder (for example with the Hugging Face dataset), use a
name from step 4. If step 10 fails, fix the key before going on: steps 11 and 12 would
just print the CLIP output.

## 5. Optional: explore it in notebooks

Two Jupyter notebooks in [notebooks/](notebooks/) show the same engine as pictures:

| notebook | what it shows |
|---|---|
| `01_data_viz.ipynb` | the data before any model: sample photos, label distributions, aspect ratios, why raw pixels are a poor similarity |
| `02_query_and_cluster_viz.ipynb` | a search with its scores, calibration, outliers, how K was chosen, each cluster as a mosaic and a t-SNE map, clusters vs product labels, `assign` |

```bash
uv sync --extra data --extra notebooks   # adds Jupyter and matplotlib
uv run jupyter lab notebooks/
```

They need the images from section 2. Notebook 02 builds `index.npz` and the clustering
itself if they are missing. Clear the outputs before you commit a notebook: they contain
dataset photos, and a test fails if you forget.

## What it does

**🔎 Search.** Query with any image (a path or a URL) and get the most similar images,
each with a **score in [0, 1]** and an **explanation** of what they share:

```console
$ vsim search dress.jpg -k 3 --index index.npz     # a dress that is not in the index
611584005  0.715  both: close-up of a product, dress, blue, floral; different format (studio product photo vs sale banner)
707363002  0.602  both: studio product photo, floral; different format (studio product photo vs sale banner)
569523002  0.523  both: studio product photo, close-up of a product, floral
```

**🗂️ Cluster.** Group the folder into **automatically named** clusters (it picks K
itself), then file new images into a cluster, or flag them as **outliers**:

```console
$ vsim cluster data/images                          # 996 H&M photos
ds_f2e779a3d6f530eb
$ vsim clusters ds_f2e779a3d6f530eb                 # K=7, chosen automatically (trimmed)
[1] studio product photo: jewellery & handbag  (n=116)
[2] studio product photo: sneakers  (n=45)
[3] studio product photo: dress & tunic  (n=203)
[5] studio product photo: bra & underwear briefs  (n=83)
[6] close-up of a product: shorts & trousers  (n=136)
...
$ vsim assign sneaker.jpg ds_f2e779a3d6f530eb      # a sneaker that was not clustered
studio product photo: sneakers
```

Real output on 996 H&M catalogue photos (IDs are H&M article ids), on a laptop CPU:
indexing took about 12 s. The two queries were held out of the folder.

## How it works

```mermaid
flowchart LR
    A[folder or URL] --> B[load_image]
    B --> C["embed()<br/>CLIP or DINOv2"]
    C --> D[(index.npz)]
    C --> E[(clusters)]
    D --> F[search: top K + score + explanation]
    E --> G[assign: cluster or outlier]
```

- **One path for everything.** Indexing, querying, clustering and assignment all decode
  and embed images the same way, so queries can never drift from the index
  (train/serve skew).
- **Brute-force cosine.** One matrix-vector product per query. Below about 10⁵ images
  a vector database is not worth it.
- **Scores that mean something.** 0.9 means "more similar than 90% of real neighbour
  pairs in this catalogue". The ranking is unchanged.
- **K chosen by stability.** K-means for K = 4–12, keeping only the K values that
  give the same clusters whatever the random seed; cluster names come from
  zero-shot CLIP tags.

The reasoning behind each choice is in [docs/](docs/README.md).

## The interesting part

**CLIP reads text.** It was trained on image–caption pairs, so on catalogue images with
overlay text it can match the *banner* instead of the product. We stamp the same
"SALE -50%" strip on 50 products and query with 50 other bannered products, then
measure fixes on 998 H&M photos, against the catalogue labels (CPU):

| configuration | a bannered stranger beats the real match | same product type in top 5 | time to embed the folder |
|---|---|---|---|
| CLIP (baseline) | 10% of queries | 0.55 | 8 s |
| CLIP + text masking (OCR + inpainting) | 4% | 0.55 | 110 s (~13× slower) |
| DINOv2 (image-only, self-supervised) | **0%** | **0.62** | 13 s |

Masking also stops the engine from flagging some junk inputs: blank-after-inpainting
looks like a white studio shot. CLIP stays the default because its zero-shot tags power
the explanations and the cluster names, and it groups better by colour; DINOv2 is one
flag away (`--model dinov2-s14`).

How we evaluate, with and without labels, and what we found:
[docs/evaluation.md](docs/evaluation.md).

## Documentation

| doc | read it for |
|---|---|
| [getting-started.md](docs/getting-started.md) | step-by-step setup on Windows or macOS with VS Code, for terminal beginners |
| [usage.md](docs/usage.md) | install options, every command, the Python API, settings |
| [data.md](docs/data.md) | getting the H&M sample (or a no-account alternative) |
| [architecture.md](docs/architecture.md) | modules, on-disk formats, repo layout |
| [search.md](docs/search.md) | retrieval, the [0, 1] score, explanations, outliers |
| [clustering.md](docs/clustering.md) | choosing K, naming clusters (CLIP tags or Gemini), assignment |
| [evaluation.md](docs/evaluation.md) | evaluating without labels, and with them |
| [decisions.md](docs/decisions.md) | trade-offs, known limitations, what we would do next |
| [AGENTS.md](AGENTS.md) | contributing: conventions and the invariants the code relies on |

## License

[MIT](LICENSE). The H&M images are not included and are subject to the
[competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules).
