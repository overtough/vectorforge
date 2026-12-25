# VectorForge web demo

A small, offline Flask UI on top of the VectorForge engine. It embeds the 16-document corpus from `examples/document_search.py` as TF-IDF vectors, builds exact search plus HNSW and IVF-Flat indexes in memory, and lets you compare their ranked results, scores, latency, and exact-match overlap.

## Run

From the repository root (Python 3.10+, Flask and NumPy installed):

```bash
python3 web/app.py
# open http://127.0.0.1:5000
```

or

```bash
flask --app web.app run
```

`PORT=8000 python3 web/app.py` changes the port. The app binds to loopback only and serves no secrets; CSS, favicon, and figures are local files. No external fonts, scripts, CDNs, or third-party requests are involved. Flask's development server is intended for local use, not production.

## Routes

| Route | Purpose |
| --- | --- |
| `GET /` | Search page. Opens with the real starter query `compress vectors to save memory` on default form values so the result ladder is visible immediately. |
| `GET /search` | HTML results, empty state, or validation error. |
| `GET /api/search` | The same search as JSON. |
| `GET /media/<path>` | Read-only images from `bench/results/` and `docs/` only (`.png` and `.svg`). Anything else returns `404`. |

`/search` and `/api/search` accept the same query parameters:

| Parameter | Values | Default |
| --- | --- | --- |
| `q` | non-empty query, at most 200 characters | required |
| `k` | whole number from 1 to 10 | `5` |
| `metric` | `cosine`, `dot`, `euclidean` | `cosine` |
| `mode` | `exact`, `hnsw`, `ivf` | `hnsw` |

Example: `/api/search?q=compress+vectors+to+save+memory&k=5&metric=cosine&mode=hnsw`

Successful JSON (`200`). Shape is abridged; angle-bracket values are live per-request values, and the `results` list can contain up to `k` rows:

```json
{
  "query": "...", "k": 5, "metric": "cosine", "mode": "hnsw",
  "results": [{"rank": 1, "id": "pq", "text": "...", "score": 0.507061, "bar": 100.0}],
  "latency_ms": "<milliseconds>",
  "overlap": {"matched": 5, "total": 5, "rate": 1.0},
  "index": {"type": "hnsw", "count": 16, "dim": 135, "metric": "cosine",
            "has_index": true, "params": {"M": 6, "...": "..."}, "memory_bytes": "<bytes>"},
  "notice": ""
}
```

Field notes:

- `score` is the raw metric value: cosine or dot similarity (higher is better) or Euclidean distance (lower is better).
- `bar` is 0–100 and relative to the best hit in the returned list. Euclidean bars use a decreasing `1 / (1 + distance)` transform before scaling.
- `latency_ms` times only the requested engine search call; query embedding and the exact-search overlap check are outside the timer.
- `overlap` is `null` for exact mode. For ANN modes it is `{"matched", "total", "rate"}`: how many of the exact results for the same query, `k` and metric the ANN result set also returned. Cosine/dot drop zero-similarity rows first; Euclidean counts every row. This is a small-demo diagnostic, not the benchmark Recall@K formula, because the returned sets are filtered for this demo.
- `index.params` comes from the live engine metadata; `memory_bytes` is the index's own packed footprint, not the shared vector store.
- `notice` explains an empty result set; otherwise it is `""`.

Errors return `400`:

- JSON API: `{"error": "Enter a search query.", "field": "query"}` (`field` is one of `query`, `k`, `metric`, `mode`).
- HTML `/search`: the same message escaped in the page's error state, with the form kept usable.

## Behaviour

- Cosine and dot search drop zero-similarity padding. TF-IDF vectors are non-negative, so a zero score means no shared terms; a search can therefore show fewer than `k` rows. Euclidean search returns up to `k` nearest rows.
- A valid query containing no indexed terms (only stopwords or unknown words) returns `200` with `results: []` and an explanatory `notice`.
- Empty or oversized queries, non-integer or out-of-range `k`, and unknown `metric`/`mode` values return `400`.
- All three engines per metric are built once per process and cached; nothing is written to disk at runtime.
- Templates auto-escape all user input. HTML responses include a restrictive Content-Security-Policy and `X-Content-Type-Options: nosniff`.

## Files

- `web/app.py` — corpus/engine cache, validation, search payload, routes, media allow-list.
- `web/templates/index.html` — one template for home, results, empty, and error states.
- `web/static/style.css`, `web/static/favicon.svg` — local styling and icon.
- `web/README.md` — this file.
- `tests/test_web_ui.py` — Flask test-client tests (no server, no network).

## Tests

```bash
python3 -m unittest discover -s tests -p 'test_web_ui.py' -v
python3 -m unittest discover -s tests
```

The UI tests cover home rendering, HTML and JSON search, exact vs ANN paths, metric ordering, input bounds and validation, escaping, empty results, the media allow-list, and security headers.

## Limitations

- Demo scale: 16 documents and fixed index parameters (`M=6`, `ef_construction=100`, `ef_search=50`; IVF defaults `nlist=64`, `nprobe=8`, `kmeans_iters=20`). Corpus and index settings are not configurable from the UI.
- TF-IDF keyword matching, not semantic embeddings. English stopwords and unknown terms are ignored.
- Engines live in memory for one process; a restart rebuilds them. Flask's development server is not a production deployment.
- Latency shown in the UI is measured live on the local machine; it is not a benchmark claim. Committed benchmark plots are displayed as static repository artifacts.
