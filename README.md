# Image Search Engine

A local, containerized image search engine. Images are encoded with CLIP (`openai/clip-vit-base-patch32`), stored on local disk, indexed in Qdrant, and searched from a Vite + React interface backed by FastAPI.

No cloud services are required. There is no S3 bucket, no Pinecone index, and no Streamlit runtime.

| | |
| --- | --- |
| ![Search interface, light theme](docs/screenshots/desktop-light.png) | ![Search interface, dark theme](docs/screenshots/desktop-dark.png) |
| Light theme: text search results | Dark theme: image search results |
| ![Mobile layout](docs/screenshots/mobile-light.png) | ![Mobile dark layout](docs/screenshots/mobile-dark.png) |
| Mobile layout, light theme | Mobile layout, dark theme |

## Architecture

![Architecture diagram](docs/architecture.svg)

```text
                         same origin (:5173)
  +---------------------------------------------------+
  |  Browser                                          |
  |  Vite + React + TypeScript                        |
  |  upload | text prompt | result grid | library     |
  +-------------------------+-------------------------+
                            | /api/*  (dev proxy or nginx)
                            v
  +-------------------------+-------------------------+
  |  FastAPI (:8000)                                   |
  |                                                    |
  |   main.py        routes, validation, CORS          |
  |   service/       locking, bootstrap, ingest        |
  |   encoder/       CLIP image and text towers        |
  |   objectstore/   local image files                 |
  |   vectorstore/   Qdrant client wrapper             |
  +----------+-----------------------------+-----------+
             |                             |
             v                             v
  +----------+------------+      +---------+-------------+
  |  Qdrant (:6333)       |      |  Local disk           |
  |  image_search         |      |  /app/data/images     |
  |  512-d cosine HNSW    |      |  seeded from          |
  |  payload: key         |      |  sample_imgs/         |
  +-----------------------+      +-----------------------+
```

Docker Compose runs three services:

| Service | Image | Port | Persistent volume |
| --- | --- | --- | --- |
| `frontend` | nginx serving the Vite build, proxying `/api` | `5173:80` | none |
| `backend` | Python 3.11 + FastAPI + CPU PyTorch | `8000:8000` | `image_data` at `/app/data` |
| `qdrant` | `qdrant/qdrant:latest` | `6333:6333` | `qdrant_storage` at `/qdrant/storage` |

A fourth volume, `hf_cache`, stores the Hugging Face model files under `/root/.cache/huggingface` so restarts do not download CLIP again.

## Pipeline

![Ingest and search pipeline](docs/pipeline.svg)

```text
INGEST
======

  file bytes
     |
     v
  [ Pillow decode ] --> reject invalid images
     |
     v
  [ save to DATA_DIR ] --> flat sanitized key, e.g. cat_0008.jpg
     |
     v
  [ CLIP image encoder ] --> 512 floats
     |
     v
  [ L2 normalize ] --> unit vector
     |
     v
  [ Qdrant upsert ] --> point id = uuid5(key), payload = { key }

  At startup the backend also copies sample_imgs/ into an empty store and
  indexes any file that is not already in the Qdrant collection.

SEARCH BY IMAGE
===============

  uploaded image --> decode --> CLIP image encoder --> normalize
                                                          |
                                                          v
                                              [ Qdrant cosine search ]
                                                          |
                                                          v
                                     [ top_k matches: key + score ]
                                                          |
                                                          v
                        [ read DATA_DIR/<key> ] --> JSON urls + scores --> UI

SEARCH BY TEXT
==============

  text prompt --> CLIP text encoder --> normalize --> same Qdrant search
```

## How it works

### 1. CLIP embeddings

CLIP (Contrastive Language-Image Pretraining) trains two encoders side by side: a vision transformer for images and a text transformer for captions. During training, the model sees batches of image and caption pairs. The loss pulls each image vector toward its matching caption vector and pushes it away from the other captions in the batch. This is a contrastive objective, often written as symmetric InfoNCE.

The result is a shared embedding space. A photo of a cat and the phrase "a cat" end up near each other even though one input is pixels and the other is tokens.

```text
                      image embedding space (512 dimensions)

      "a dog" o
               \            o dog photo (indexed)
                \          /
                 \        /
                  o  "a cat" / cat photo (indexed)
```

For `clip-vit-base-patch32`:

```text
  image input       224 x 224 pixels
  patch size        32 x 32 pixels
  patch grid        7 x 7 = 49 patches
  vision encoder    ViT-B, 12 layers, width 768
  text encoder      12 layers, width 512, context 77 tokens
  projection head   both towers map to 512 dimensions
  output            one 512-d vector per image or text
```

The model is loaded lazily on the first encode call. Importing the app or answering `/api/health` does not load weights.

### 2. Normalization and cosine similarity

Both towers emit vectors in the same 512-dimensional space. `Embedding` normalizes every vector to unit length:

```text
                 v
  unit(v) = ------------
             ||v||_2
```

For unit vectors, cosine similarity simplifies to a dot product:

```text
  cos(q, x) = (q . x) / (||q|| ||x||)
            = q . x                      when ||q|| = ||x|| = 1
```

Qdrant uses cosine distance internally. Qdrant returns a score where higher means more similar, which is the value shown in the UI as a percentage (`score * 100`, clamped to 0 to 100). With CLIP, unrelated images usually land in the 0.1 to 0.4 range, while near duplicates or strongly related images score higher.

```text
  query q       indexed x1     indexed x2     indexed x3
     |              |              |              |
     v              v              v              v
  [0.21, ...]   [0.20, ...]    [0.55, ...]    [-0.10, ...]
     \              \              \              \
      cos = 0.87     cos = 0.71     cos = 0.44     cos = 0.29
                           |
                     sort descending, keep top_k
```

### 3. Vector search with Qdrant

The collection is created at startup if it does not exist:

```python
VectorParams(size=512, distance=Distance.COSINE)
```

Each point stores:

```text
  id       UUIDv5(namespace=URL, name=image_key)   deterministic, so re-upsert is idempotent
  vector   512 normalized floats
  payload  {"key": "cat_0008.jpg"}
```

Deterministic IDs mean the same file name maps to the same point every time. Re-ingesting a file overwrites its vector instead of growing duplicate points.

For large collections, Qdrant indexes vectors with HNSW (Hierarchical Navigable Small World), a multilayer proximity graph:

```text
  layer 2 (sparse)     A -------- E
                        \          \
  layer 1 (medium)      A -- C -- E -- G
                        \   / \   /    \
  layer 0 (all points)  A-B-C-D-E-F-G-H-I

  Search starts at an entry point in the top sparse layer, greedily moves
  toward the query vector, then descends layer by layer to refine neighbors.
```

HNSW trades a small amount of recall for a large speed gain over exact brute-force scanning. With a few hundred or thousand images Qdrant can search the graph quickly, and the exact same API scales to millions of points or a Qdrant server with tuned `m`, `ef_construct`, and search `ef` parameters.

```text
  QdrantStore methods
  -------------------
  load()      connect (server with retry, or embedded path), ensure collection
  add()       upsert PointStruct list with normalized vectors
  search()    query_points (or legacy search), return [(key, score)]
  keys()      scroll paginated payloads to list indexed keys
  has()       retrieve by deterministic point id
  count       exact count from Qdrant
```

### 4. Local image storage

AWS S3 is replaced by a local filesystem store (`LocalImageStore`) rooted at `DATA_DIR`:

```text
  data/
    images/                 <- served through /api/images/{key}
      airplane_0001.jpg
      car_0003.jpg
      cat_0008.jpg
      dog_0017.jpg
      uploaded_file_ab12...png
    qdrant_local/           <- only used with QDRANT_LOCAL_PATH in local dev
```

Keys are flat file names. Uploads are sanitized: path separators and unsafe characters are stripped, collisions receive a UUID suffix, and `get_path` resolves the candidate path and rejects anything outside the store root. This blocks `../` traversal while keeping URLs simple.

### 5. Backend service

```text
  FastAPI request
      |
      v
  run_in_threadpool(...)       keeps the event loop responsive for CPU work
      |
      v
  SearchService (RLock)        serializes model and index mutations
      |
      +-- ensure_indexed()     seed sample images, index pending files
      +-- search_image()       encode image, search Qdrant, format results
      +-- search_text()        encode text, search Qdrant, format results
      +-- ingest_files()       validate, save to disk, index new files
```

Startup uses FastAPI's lifespan hook to run `ensure_indexed` in a worker thread before the server accepts traffic. Pending files are encoded in batches of 16. Uploads are validated by fully decoding them with Pillow before anything is written to disk.

### 6. Frontend

The UI is a Vite + React 19 + TypeScript app in `frontend/`.

```text
  frontend/src/
    App.tsx                 state, theme, search and ingest flows
    api.ts                  typed fetch helpers, error normalization
    styles.css              design tokens, layout, light and dark themes
    components/
      UploadZone.tsx        drag and drop, file input, preview, replace/remove
      ResultsGrid.tsx       ranked cards, similarity bars, empty/loading/error states
      SampleStrip.tsx       clickable sample images from the collection
      IngestControl.tsx     multi-file upload to grow the collection
```

Design notes:

- Warm paper and ink palette with one rust accent, serif display type (`Instrument Serif`), interface type (`Manrope`), and mono metadata (`IBM Plex Mono`), all bundled locally through Fontsource so the UI works offline.
- A working light and dark theme toggle stores the choice in `localStorage` and respects `prefers-color-scheme` on first visit.
- Keyboard support: tabs respond to arrow keys, all controls are native buttons or inputs, focus rings are visible, and `prefers-reduced-motion` disables transitions and animations.
- Every data view has empty, loading, and error states with text, not color alone.

In development Vite proxies `/api` to `http://localhost:8000`. In the container, nginx serves `dist/` and proxies `/api/` to the `backend` service, so the browser always uses one origin.

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/api/health` | none | `{ status, images_indexed, model }` |
| GET | `/api/samples` | none | `{ samples: [{ key, url }] }` |
| GET | `/api/images/{key}` | none | image bytes |
| POST | `/api/search` | `multipart/form-data`: `file`, optional `top_k` | `{ results: [{ key, url, score }], top_k }` |
| POST | `/api/search/text` | JSON `{ "query": "...", "top_k": 6 }` | `{ results: [...], top_k, query }` |
| POST | `/api/ingest` | `multipart/form-data`: `files` (one or more) | `{ ingested, images_indexed, results }` |

`top_k` is clamped to 1 through 24. Invalid images return `400`. Search scores are cosine similarity values rounded to four decimals.

Example:

```bash
curl -F "file=@sample_imgs/cat_0008.jpg" -F "top_k=3" http://localhost:8000/api/search

curl -X POST http://localhost:8000/api/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "a dog wearing a collar", "top_k": 3}'
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `/app/data/images` | Local image directory |
| `SAMPLE_DIR` | `/app/sample_imgs` | Seed images copied into an empty store |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | empty | Optional Qdrant API key |
| `QDRANT_COLLECTION` | `image_search` | Qdrant collection name |
| `QDRANT_LOCAL_PATH` | empty | Use embedded Qdrant at a path or `:memory:` instead of a server |
| `MODEL_NAME` | `openai/clip-vit-base-patch32` | Hugging Face model id |
| `ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated CORS origins |
| `TOP_K_DEFAULT` | `6` | Default result count |
| `VITE_API_TARGET` | `http://localhost:8000` | Vite dev proxy target |

Copy `.env.example` to `.env` for local overrides.

## Run with Docker

```bash
docker compose up --build
```

- UI: http://localhost:5173
- API docs: http://localhost:8000/docs
- Qdrant dashboard: http://localhost:6333/dashboard

On a cold start the backend downloads CLIP into the `hf_cache` volume and indexes the bundled `sample_imgs/`. The healthcheck allows up to about two minutes for that first boot; the frontend container waits for the backend to become healthy.

Reset images, index, and cached model:

```bash
docker compose down -v
```

## Local development

Backend:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements-dev.txt

# Embedded Qdrant, no separate server needed:
QDRANT_LOCAL_PATH=./data/qdrant_local \
  uvicorn app.main:app --app-dir backend --reload --port 8000
```

Or run a local Qdrant server and leave `QDRANT_URL` at its default.

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Tests:

```bash
python -m pytest backend/tests -q
```

Model-dependent tests skip automatically when the CLIP weights are not cached locally.

## Project layout

```text
image-search-engine/
  backend/
    app/
      main.py               FastAPI routes and lifespan
      config.py             environment settings
      logger.py
      encoder/embedding.py  lazy CLIP image and text encoding
      vectorstore/qdrant_store.py
      objectstore/local_store.py
      service/search.py     bootstrap, search, ingest
    tests/test_smoke.py
    requirements.txt
    requirements-dev.txt
    Dockerfile
  frontend/
    src/                    React app and components
    nginx.conf              container proxy and SPA fallback
    Dockerfile
  docs/
    architecture.svg
    pipeline.svg
    screenshots/
  sample_imgs/              seed images
  docker-compose.yml
  .env.example
```

## Topics and techniques

| Topic | Where it appears | Why it matters |
| --- | --- | --- |
| Contrastive multimodal learning | CLIP model | Aligns images and text in one vector space |
| Vision Transformer (ViT) | CLIP image tower | Splits an image into patches and attends across them |
| Embeddings | `encoder/embedding.py` | Turns images and text into comparable vectors |
| L2 normalization | `Embedding._normalize` | Makes cosine similarity a plain dot product |
| Cosine similarity | Qdrant `Distance.COSINE` | Ranks results by direction, not magnitude |
| Approximate nearest neighbors | Qdrant HNSW index | Fast top-k retrieval as collections grow |
| Idempotent upserts | `point_id` UUIDv5 | Re-indexing a file replaces its point |
| Content-oriented storage | `LocalImageStore` | Decouples vector metadata from image bytes |
| Path traversal defense | key sanitization | Keeps file reads inside the store root |
| Async API with threadpool offload | FastAPI endpoints | Keeps model and disk work off the event loop |
| Concurrency control | `SearchService._lock` | Prevents interleaved index mutations |
| Lifespan bootstrap and retries | `main.py`, `QdrantStore.load` | Handles cold starts and container ordering |
| Incremental indexing | `ingest_files`, pending scan | Avoids re-encoding unchanged images |
| Same-origin reverse proxy | `nginx.conf`, `vite.config.ts` | Removes CORS friction in production |
| Accessible theming | `styles.css`, `App.tsx` | Working light and dark modes with focus states |

## Known limits and next steps

- Encoding runs on CPU in Docker by default. A CUDA base image and GPU passthrough would speed up large ingests.
- Deleting an image from disk does not remove its point from Qdrant yet. A delete endpoint that removes both the file and the point would keep them in sync.
- Search and ingest are serialized per process by a lock. Multiple backend replicas would need shared storage and Qdrant server mode with external coordination.
- Qdrant's HNSW parameters (`m`, `ef_construct`, search `ef`) use defaults here. Tuning them makes sense only after measuring recall and latency on a real collection.
- Quantization (scalar or binary) can cut memory for very large collections at a small recall cost.
- The test suite covers API routes and validation; end-to-end tests with a real Qdrant server and model weights would add confidence.
