"""Flask test-client coverage for the offline VectorForge web UI."""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.document_search import DOCUMENTS  # noqa: E402
from web import create_app  # noqa: E402
from web.app import MAX_K, MAX_QUERY_LENGTH, STARTER_QUERY  # noqa: E402

DOC_TEXT = dict(DOCUMENTS)


class WebUITestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()

    def get_json(self, **overrides):
        query = {
            "q": "compress vectors to save memory",
            "k": 5,
            "metric": "cosine",
            "mode": "hnsw",
        }
        query.update(overrides)
        response = self.client.get("/api/search", query_string=query)
        return response, response.get_json()

    # ------------------------------------------------------------------ pages
    def test_home_renders_form_and_starter_results(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/html")
        html = response.get_data(as_text=True)
        for marker in (
            'name="q"',
            'name="k"',
            'name="metric"',
            'name="mode"',
            'action="/search"',
            'method="get"',
            f'maxlength="{MAX_QUERY_LENGTH}"',
            f'max="{MAX_K}"',
            f'value="{STARTER_QUERY}"',
            "Starter results",
            "Index inspection",
            'href="/static/style.css"',
            'href="/media/docs/architecture.png"',
            'href="/media/bench/results/recall_vs_latency.png"',
        ):
            self.assertIn(marker, html)

        # The starter query is a real search, rendered with default HNSW mode.
        api_response, data = self.get_json(
            q=STARTER_QUERY, k=5, metric="cosine", mode="hnsw"
        )
        self.assertEqual(api_response.status_code, 200)
        self.assertIn('data-mode="hnsw"', html)
        result_ids = re.findall(r'data-result-id="([^"]+)"', html)
        self.assertEqual(result_ids, [row["id"] for row in data["results"]])
        self.assertGreater(len(result_ids), 3)
        overlap = data["overlap"]
        self.assertIn(f'{overlap["matched"]}/{overlap["total"]}', html)
        self.assertEqual(html.count('class="is-active"'), 1)
        self.assertNotIn("<script", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_exact_search_html_returns_ranked_results(self):
        response = self.client.get(
            "/search",
            query_string={
                "q": "bread baking with yeast",
                "k": 3,
                "metric": "cosine",
                "mode": "exact",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/html")
        html = response.get_data(as_text=True)
        self.assertEqual(
            re.findall(r'data-result-id="([^"]+)"', html), ["sourdough"]
        )
        self.assertIn("Ranked results", html)
        self.assertIn("baseline", html)
        self.assertIn('data-mode="exact"', html)
        self.assertEqual(html.count('class="is-active"'), 1)
        self.assertIn("bread rises slowly", html)
        self.assertIn("1 shown of up to 3 requested", html)
        self.assertIn("Zero-similarity padding is omitted", html)
        self.assertIn('class="bar-fill"', html)
        self.assertIn("--bar: 100.0%", html)

    def test_empty_and_unknown_queries_render_states(self):
        for query in ("xyzzy plugh", "the and of", "12345"):
            response, data = self.get_json(q=query, mode="hnsw")
            self.assertEqual(response.status_code, 200, query)
            self.assertEqual(data["results"], [])
            self.assertIn("No documents matched", data["notice"])
            self.assertEqual(data["latency_ms"], 0.0)
            self.assertEqual(
                data["overlap"], {"matched": 0, "total": 0, "rate": 0.0}
            )

        response, data = self.get_json(q="xyzzy plugh", mode="exact")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["results"], [])
        self.assertIsNone(data["overlap"])
        self.assertIn("No documents matched", data["notice"])

        response = self.client.get(
            "/search", query_string={"q": "xyzzy plugh", "mode": "hnsw"}
        )
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("No documents matched", html)
        self.assertIn('class="empty-state"', html)
        self.assertNotIn("data-result-id=", html)

    def test_html_output_is_escaped(self):
        payloads = (
            ("<script>alert(1)</script> bread", "&lt;script&gt;alert(1)&lt;/script&gt;"),
            (
                '"><img src=x onerror=alert(1)> bread',
                "&lt;img src=x onerror=alert(1)&gt;",
            ),
        )
        for payload, escaped in payloads:
            response = self.client.get(
                "/search",
                query_string={"q": payload, "k": 1, "mode": "exact"},
            )
            self.assertEqual(response.status_code, 200, payload)
            html = response.get_data(as_text=True)
            self.assertNotIn(payload, html)
            self.assertNotIn("<script>", html)
            self.assertNotIn("<img src=x", html)
            self.assertIn(escaped, html)
            self.assertIn('data-result-id="sourdough"', html)

    # -------------------------------------------------------------------- API
    def test_api_search_shape_and_ordering(self):
        response, data = self.get_json(
            q="compress vectors to save memory", mode="exact"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "application/json")
        self.assertEqual(data["mode"], "exact")
        self.assertEqual(data["metric"], "cosine")
        self.assertEqual(data["query"], "compress vectors to save memory")
        self.assertEqual(data["k"], 5)
        self.assertEqual(data["notice"], "")
        self.assertIsNone(data["overlap"])
        self.assertGreaterEqual(data["latency_ms"], 0.0)

        results = data["results"]
        self.assertEqual(len(results), 5)
        self.assertEqual([row["rank"] for row in results], [1, 2, 3, 4, 5])
        ids = [row["id"] for row in results]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "pq")
        scores = [row["score"] for row in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(min(scores), 0.0)  # zero padding filtered out
        for row in results:
            self.assertEqual(
                set(row), {"rank", "id", "text", "score", "bar"}
            )
            self.assertEqual(row["text"], DOC_TEXT[row["id"]])
            self.assertGreater(row["bar"], 0.0)
            self.assertLessEqual(row["bar"], 100.0)
        bars = [row["bar"] for row in results]
        self.assertEqual(bars, sorted(bars, reverse=True))
        self.assertEqual(results[0]["bar"], 100.0)

        index = data["index"]
        self.assertEqual(index["type"], "exact")
        self.assertEqual(index["count"], 16)
        self.assertEqual(index["dim"], 135)
        self.assertEqual(index["metric"], "cosine")
        self.assertFalse(index["has_index"])
        self.assertEqual(index["params"], {})
        self.assertEqual(index["memory_bytes"], 0)

    def test_exact_vs_ann_overlap_and_index_switching(self):
        response, exact = self.get_json(mode="exact")
        self.assertEqual(response.status_code, 200)
        exact_ids = {row["id"] for row in exact["results"]}
        self.assertEqual(len(exact_ids), 5)

        for mode in ("hnsw", "ivf"):
            response, data = self.get_json(mode=mode)
            self.assertEqual(response.status_code, 200, mode)
            self.assertEqual(data["mode"], mode)
            self.assertEqual(data["index"]["type"], mode)
            self.assertTrue(data["index"]["has_index"])
            self.assertEqual(data["index"]["metric"], "cosine")
            self.assertEqual(data["index"]["count"], 16)
            self.assertGreater(data["index"]["memory_bytes"], 0)
            if mode == "hnsw":
                params = data["index"]["params"]
                self.assertEqual(params["M"], 6)
                self.assertEqual(params["ef_construction"], 100)
                self.assertEqual(params["ef_search"], 50)
                self.assertGreater(params["edges"], 0)
                self.assertNotIn("levels", params)
            else:
                params = data["index"]["params"]
                self.assertEqual(params["nlist"], 64)
                self.assertEqual(params["clusters"], 16)
                self.assertEqual(params["nprobe"], 8)

            ann_ids = {row["id"] for row in data["results"]}
            self.assertGreater(len(ann_ids), 0)
            self.assertLessEqual(len(ann_ids), 5)
            overlap = data["overlap"]
            self.assertEqual(set(overlap), {"matched", "total", "rate"})
            self.assertEqual(overlap["total"], len(exact_ids))
            self.assertEqual(overlap["matched"], len(ann_ids & exact_ids))
            self.assertGreaterEqual(overlap["matched"], 1)
            self.assertAlmostEqual(
                overlap["rate"], overlap["matched"] / overlap["total"], places=5
            )

        response, dot = self.get_json(metric="dot", mode="exact")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(dot["index"]["metric"], "dot")
        scores = [row["score"] for row in dot["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(dot["results"][0]["id"], "pq")
        self.assertEqual(dot["results"][0]["bar"], 100.0)

    def test_euclidean_is_lower_is_better(self):
        response, data = self.get_json(
            q="bread baking with yeast", k=5, metric="euclidean", mode="exact"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["index"]["metric"], "euclidean")
        self.assertEqual(len(data["results"]), 5)
        self.assertEqual(data["results"][0]["id"], "sourdough")
        scores = [row["score"] for row in data["results"]]
        self.assertEqual(scores, sorted(scores))
        self.assertTrue(all(score >= 0.0 for score in scores))
        bars = [row["bar"] for row in data["results"]]
        self.assertEqual(bars, sorted(bars, reverse=True))
        self.assertEqual(data["results"][0]["bar"], 100.0)

        # Euclidean always returns distances, so ANN overlap counts all k rows.
        response, ann = self.get_json(
            q="bread baking with yeast", k=5, metric="euclidean", mode="hnsw"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(ann["overlap"]["total"], 5)
        self.assertEqual(len(ann["results"]), 5)

    def test_defaults_and_bounds(self):
        response, data = self.get_json(q="compress vectors to save memory")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["k"], 5)
        self.assertEqual(data["metric"], "cosine")
        self.assertEqual(data["mode"], "hnsw")

        response, data = self.get_json(
            q="compress vectors to save memory", k=MAX_K, mode="exact"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["k"], MAX_K)
        self.assertLessEqual(len(data["results"]), MAX_K)

        at_limit = "bread " + "z" * (MAX_QUERY_LENGTH - len("bread "))
        self.assertEqual(len(at_limit), MAX_QUERY_LENGTH)
        response = self.client.get(
            "/search",
            query_string={"q": at_limit, "k": 1, "mode": "exact"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(
            'data-result-id="sourdough"', response.get_data(as_text=True)
        )

        response = self.client.get(
            "/search", query_string={"q": "bread", "k": 1, "mode": "exact"}
        )
        self.assertEqual(response.status_code, 200)

    # ------------------------------------------------------------- validation
    def test_empty_and_oversized_queries_return_400(self):
        for params in ({}, {"q": ""}, {"q": "   "}):
            response = self.client.get("/search", query_string=params)
            self.assertEqual(response.status_code, 400, params)
            html = response.get_data(as_text=True)
            self.assertIn("Enter a search query.", html)
            self.assertIn('role="alert"', html)
            self.assertIn('name="q"', html)

            api = self.client.get("/api/search", query_string=params)
            self.assertEqual(api.status_code, 400, params)
            self.assertEqual(api.mimetype, "application/json")
            payload = api.get_json()
            self.assertEqual(payload["field"], "query")
            self.assertEqual(payload["error"], "Enter a search query.")

        oversized = "bread " + "x" * (MAX_QUERY_LENGTH + 25)
        response = self.client.get("/search", query_string={"q": oversized})
        self.assertEqual(response.status_code, 400)
        html = response.get_data(as_text=True)
        self.assertIn(
            f"Keep the query to {MAX_QUERY_LENGTH} characters or fewer.", html
        )
        self.assertNotIn(oversized, html)  # form value is truncated

        api = self.client.get("/api/search", query_string={"q": oversized})
        self.assertEqual(api.status_code, 400)
        self.assertEqual(api.get_json()["field"], "query")

    def test_bad_k_returns_400(self):
        for bad_k in (
            "0",
            "-1",
            str(MAX_K + 1),
            "abc",
            "1.5",
            "",
            "999999999999999999999999",
            "+3",
        ):
            response = self.client.get(
                "/api/search", query_string={"q": "bread", "k": bad_k}
            )
            self.assertEqual(response.status_code, 400, bad_k)
            self.assertEqual(response.mimetype, "application/json")
            payload = response.get_json()
            self.assertEqual(payload["field"], "k", bad_k)
            self.assertIn(f"between 1 and {MAX_K}", payload["error"])

            html = self.client.get(
                "/search", query_string={"q": "bread", "k": bad_k}
            )
            self.assertEqual(html.status_code, 400, bad_k)
            self.assertIn('role="alert"', html.get_data(as_text=True))

    def test_unknown_metric_and_mode_return_400(self):
        for field, value, expected in (
            ("metric", "manhattan", "Unknown metric."),
            ("mode", "bogus", "Unknown index mode."),
            ("metric", "", "Unknown metric."),
            ("mode", "", "Unknown index mode."),
        ):
            params = {"q": "bread", field: value}
            response = self.client.get("/api/search", query_string=params)
            self.assertEqual(response.status_code, 400, (field, value))
            payload = response.get_json()
            self.assertEqual(payload["field"], field)
            self.assertIn(expected, payload["error"])

            html = self.client.get("/search", query_string=params)
            self.assertEqual(html.status_code, 400, (field, value))
            self.assertIn(expected, html.get_data(as_text=True))

    # ------------------------------------------------------ media and headers
    def test_media_allowlist(self):
        for name, mimetype in (
            ("docs/architecture.png", "image/png"),
            ("docs/architecture.svg", "image/svg+xml"),
            ("bench/results/recall_vs_latency.png", "image/png"),
        ):
            response = self.client.get(f"/media/{name}")
            self.assertEqual(response.status_code, 200, name)
            self.assertEqual(response.mimetype, mimetype, name)
            self.assertEqual(
                response.headers.get("X-Content-Type-Options"), "nosniff"
            )
            self.assertGreater(len(response.get_data()), 0)
            response.close()

        for name in (
            "README.md",
            "docs/make_architecture.py",
            "docs/missing.png",
            "docs/../README.md",
            "docs/..%2fREADME.md",
            "docs/%2e%2e/README.md",
            "bench/results/scale.json",
            "bench/results/",
            "web/app.py",
            "static/style.css",
        ):
            response = self.client.get(f"/media/{name}")
            self.assertEqual(response.status_code, 404, name)

    def test_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(response.headers.get("Referrer-Policy"), "no-referrer")
        csp = response.headers.get("Content-Security-Policy", "")
        for directive in (
            "default-src 'none'",
            "img-src 'self'",
            "style-src 'self' 'unsafe-inline'",
            "form-action 'self'",
            "frame-ancestors 'none'",
        ):
            self.assertIn(directive, csp)
        self.assertNotIn("script-src", csp)

        response = self.client.get("/search", query_string={"q": ""})
        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "default-src 'none'", response.headers.get("Content-Security-Policy", "")
        )

        response = self.client.get("/api/search", query_string={"q": "bread"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertIsNone(response.headers.get("Content-Security-Policy"))


if __name__ == "__main__":
    unittest.main()
