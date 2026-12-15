import asyncio
import json
import os
import sqlite3
import threading
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not find_spec("fastapi") or not find_spec("httpx"):
    raise unittest.SkipTest("Install the service and test extras")

import httpx

from fastapi_docs_qa.retrieval import BM25, chunks
from fastapi_docs_qa.service import create_app


def index():
    return BM25(
        list(
            chunks(
                "body",
                "# Input\nUse a model for the request body.\n## Output\nChoose a response model.",
                layout="context",
            )
        )
    )


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    timer: asyncio.TimerHandle

    async def asyncSetUp(self):
        # Keep test timers advancing in sandboxes that block asyncio socket wakeups.
        loop = asyncio.get_running_loop()

        def tick():
            self.timer = loop.call_later(0.01, tick)

        tick()
        self.addCleanup(lambda: self.timer.cancel())


class ServiceTests(AsyncTests):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.build = self.enterContext(
            patch("fastapi_docs_qa.service.build", side_effect=lambda *_: index())
        )
        self.app = create_app("bm25", timeout=1)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://test"
            )
        )
        self.question = {"question": "Which model handles the request body?"}

    async def test_request_ids_and_logs_exclude_user_data(self):
        with self.assertLogs("uvicorn.error.qa", level="INFO") as logs:
            response = await self.client.post(
                "/v1/answers?key=private",
                headers={"X-Request-ID": "private"},
                json={"question": "Which private model handles the request body?"},
            )
            other = await self.client.get("/private")
        rid = response.headers["x-request-id"]
        self.assertRegex(rid, r"^[0-9a-f]{32}$")
        self.assertNotEqual(rid, other.headers["x-request-id"])
        self.assertNotIn("private", str(logs.output))
        row = json.loads(logs.records[0].getMessage())
        self.assertEqual(row["request_id"], rid)
        self.assertEqual(row["route"], "/v1/answers")
        self.assertEqual(row["status"], 200)
        self.assertGreaterEqual(row["duration_ms"], 0)
        self.assertEqual(row["action"], response.json()["action"])

    async def test_metrics_separate_routes_and_exclude_probes(self):
        for question in (
            self.question["question"],
            "Which response?",
            "How do I refuel an airplane?",
        ):
            await self.client.post("/v1/answers", json={"question": question})
        await self.client.post("/v1/search", json={"question": "secret", "k": 0})
        await self.client.get("/ready")
        await self.client.get("/health")
        response = await self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        metrics = response.json()
        self.assertEqual(metrics["routes"]["/v1/answers"]["statuses"], {"200": 3})
        self.assertEqual(metrics["routes"]["/v1/search"]["statuses"], {"422": 1})
        self.assertEqual(metrics["actions"], {"answer": 1, "clarify": 1, "decline": 1})
        self.assertNotIn("secret", response.text)
        self.assertFalse(metrics["busy"])
        self.assertGreaterEqual(metrics["startup_ms"], 0)
        self.assertGreaterEqual(metrics["routes"]["/v1/answers"]["p95_ms"], 0)
        self.assertEqual(metrics, (await self.client.get("/metrics")).json())

    async def test_invalid_deadline_rejected(self):
        for timeout in (-1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                create_app("bm25", timeout=timeout)

    async def test_web_app_and_previews(self):
        page = await self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn('id="question"', page.text)
        self.assertIn("default-src 'self'", page.headers["content-security-policy"])
        for name in ("app.js", "style.css", "book.svg"):
            self.assertEqual(
                (await self.client.get("/assets/" + name)).status_code, 200
            )
        self.assertEqual((await self.client.get("/assets/service.py")).status_code, 404)
        answer = (await self.client.post("/v1/answers", json=self.question)).json()
        self.assertEqual([s["ref"] for s in answer["sources"]], answer["citations"])
        self.assertEqual([s["url"] for s in answer["sources"]], answer["links"])
        self.assertIn("Use a model for the request body.", answer["sources"][0]["text"])
        self.assertIn("Input", answer["sources"][0]["heading"])
        for src in answer["sources"]:
            self.assertIn(src["text"].splitlines()[src["line_index"]], answer["text"])

    async def test_health_contract_and_index_reuse(self):
        self.assertEqual((await self.client.get("/health")).status_code, 200)
        self.assertEqual((await self.client.get("/ready")).json()["engine"], "bm25")
        schema = (await self.client.get("/openapi.json")).json()
        self.assertIn("503", schema["paths"]["/v1/answers"]["post"]["responses"])
        result = await self.client.post("/v1/search", json={**self.question, "k": 1})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json()["hits"]), 1)
        self.assertIn("#L", result.json()["hits"][0]["url"])
        result = await self.client.post("/v1/answers", json=self.question)
        self.assertEqual(result.status_code, 200)
        out = result.json()
        self.assertEqual(out["version"], "0.115.12")
        self.assertEqual(out["action"], "answer")
        self.assertEqual(out["citations"][0], "body:2-2")
        self.assertIn("#L2-L2", out["links"][0])
        self.build.assert_called_once_with("bm25", "context")

    async def test_nonanswers_are_successful(self):
        for question, action in [
            ("Which response?", "clarify"),
            ("How do I refuel an airplane?", "decline"),
        ]:
            result = await self.client.post("/v1/answers", json={"question": question})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["action"], action)
            self.assertEqual(result.json()["citations"], [])
            self.assertEqual(result.json()["sources"], [])

    async def test_bad_requests_do_not_echo_input(self):
        for path, payload in [
            ("answers", {}),
            ("answers", {"question": "   "}),
            ("answers", {"question": 1}),
            ("answers", {"question": "x" * 513}),
            ("answers", {**self.question, "engine": "secret"}),
            ("search", {**self.question, "k": True}),
            ("search", {**self.question, "k": 0}),
            ("search", {**self.question, "k": 101}),
        ]:
            with self.subTest(payload=str(payload)[:30]):
                result = await self.client.post("/v1/" + path, json=payload)
                self.assertEqual(result.status_code, 422)
                self.assertEqual(result.json()["error"]["code"], "invalid_request")
                self.assertNotIn("secret", result.text)

    async def test_malformed_body_and_route_errors_have_stable_shapes(self):
        bad = await self.client.post(
            "/v1/answers", content=b"\xff", headers={"content-type": "application/json"}
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()["error"]["code"], "bad_request")
        missing = await self.client.get("/v2/unknown")
        self.assertEqual(missing.json()["error"]["code"], "not_found")
        wrong = await self.client.get("/v1/search")
        self.assertEqual(wrong.status_code, 405)
        self.assertEqual(wrong.headers["allow"], "POST")
        self.assertEqual(wrong.json()["error"]["code"], "method_not_allowed")

    async def test_worker_error_does_not_leak_or_poison_next_request(self):
        with patch.object(BM25, "search", side_effect=RuntimeError("secret")):
            result = await self.client.post("/v1/answers", json=self.question)
            self.assertEqual(result.status_code, 500)
            self.assertNotIn("secret", result.text)
        with patch(
            "fastapi_docs_qa.service.generate", return_value={"action": "error"}
        ):
            result = await self.client.post("/v1/answers", json=self.question)
            self.assertEqual(result.status_code, 500)
        self.assertEqual(
            (await self.client.post("/v1/answers", json=self.question)).status_code, 200
        )

    async def test_saturated_worker_keeps_health_available(self):
        started = threading.Event()
        release = threading.Event()

        def slow(*args):
            started.set()
            release.wait(3)
            return []

        with patch.object(BM25, "search", slow):
            first = asyncio.create_task(
                self.client.post("/v1/search", json=self.question)
            )
            try:
                async with asyncio.timeout(1):
                    while not started.is_set():
                        await asyncio.sleep(0.005)
                self.assertEqual((await self.client.get("/health")).status_code, 200)
                busy = await self.client.post("/v1/answers", json=self.question)
                self.assertEqual(busy.status_code, 503)
                self.assertIn("retry-after", busy.headers)
                metrics = (await self.client.get("/metrics")).json()
                self.assertTrue(metrics["busy"])
                self.assertEqual(
                    metrics["routes"]["/v1/answers"]["statuses"], {"503": 1}
                )
            finally:
                release.set()
                await first

    async def test_startup_failure_fails_closed(self):
        self.build.side_effect = ValueError("digest")
        broken = create_app("bm25")
        with self.assertRaisesRegex(ValueError, "digest"):
            async with broken.router.lifespan_context(broken):
                self.fail("accepted invalid index")

    async def test_timeout_keeps_worker_reserved_until_finished(self):
        app = create_app("bm25", timeout=0.06)
        release = threading.Event()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            with patch.object(
                BM25, "search", side_effect=lambda *_: release.wait(2) and []
            ):
                try:
                    timed = await client.post("/v1/search", json=self.question)
                    self.assertEqual(timed.status_code, 504)
                    self.assertTrue((await client.get("/metrics")).json()["busy"])
                    self.assertEqual(
                        (
                            await client.post("/v1/search", json=self.question)
                        ).status_code,
                        503,
                    )
                finally:
                    release.set()
                    await app.state.active
            self.assertEqual(
                (await client.post("/v1/search", json=self.question)).status_code, 200
            )
        self.assertIsNone(app.state.backend)


class FeedbackTests(AsyncTests):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.path = Path(self.enterContext(TemporaryDirectory())) / "votes.sqlite3"
        self.enterContext(
            patch("fastapi_docs_qa.service.build", side_effect=lambda *_: index())
        )
        self.app = create_app("bm25", feedback_path=self.path)
        await self.enterAsyncContext(self.app.router.lifespan_context(self.app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url="http://test"
            )
        )

    async def ask(self, question="Which model handles the confidential request body?"):
        result = await self.client.post("/v1/answers", json={"question": question})
        self.assertEqual(result.status_code, 200)
        return result.headers["x-request-id"], result.json()

    async def test_retries_and_edits_keep_one_private_record(self):
        from fastapi_docs_qa.feedback import summary

        rid, answer = await self.ask()
        self.assertFalse(self.path.exists())
        vote = {"response_id": rid, "rating": "unhelpful", "reason": "wrong_source"}
        for _ in range(2):
            result = await self.client.put("/v1/feedback", json=vote)
            self.assertEqual(result.status_code, 200)
        self.assertEqual(summary(self.path)["total"], 1)
        self.assertEqual(summary(self.path)["reasons"], {"wrong_source": 1})
        edit = await self.client.put(
            "/v1/feedback", json={"response_id": rid, "rating": "helpful"}
        )
        self.assertEqual(edit.json(), {"rating": "helpful", "reason": None})
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        self.assertEqual(
            db.execute(
                "SELECT response_id,engine,action,rating,reason,citations FROM feedback"
            ).fetchall(),
            [
                (
                    rid,
                    "bm25",
                    answer["action"],
                    "helpful",
                    None,
                    json.dumps(answer["citations"]),
                )
            ],
        )
        self.assertNotIn(b"confidential", self.path.read_bytes())
        self.assertNotIn(b"Use a model for", self.path.read_bytes())
        self.assertEqual(summary(self.path)["reasons"], {})

    async def test_reject_unknown_forged_and_expired_ids(self):
        rid, _ = await self.ask()
        vote = {"response_id": rid, "rating": "helpful"}
        for changes in (
            {"rating": "invalid"},
            {"reason": "wrong_source"},
            {"response_id": "oops"},
            {"question": "private"},
            {"rating": "unhelpful", "reason": "other text"},
        ):
            self.assertEqual(
                (
                    await self.client.put("/v1/feedback", json=vote | changes)
                ).status_code,
                422,
            )
        for other in (
            "0" * 32,
            (await self.client.get("/health")).headers["x-request-id"],
        ):
            self.assertEqual(
                (
                    await self.client.put(
                        "/v1/feedback", json=vote | {"response_id": other}
                    )
                ).status_code,
                404,
            )
        with patch("fastapi_docs_qa.service.RECENT_LIMIT", 2):
            await self.ask()
            latest, _ = await self.ask()
        self.assertIn(latest, self.app.state.recent)
        self.assertEqual(len(self.app.state.recent), 2)
        self.assertEqual(
            (await self.client.put("/v1/feedback", json=vote)).status_code, 404
        )
        self.assertFalse(self.path.exists())

    async def test_nonanswers_are_distinct_and_feedback_failures_recover(self):
        from fastapi_docs_qa.feedback import summary

        votes = []
        for q in ["Which response?", "How do I refuel an airplane?"]:
            rid, _ = await self.ask(q)
            votes.append({"response_id": rid, "rating": "helpful"})
        self.path.mkdir()
        bad = await self.client.put("/v1/feedback", json=votes[0])
        self.assertEqual(bad.status_code, 500)
        self.assertNotIn(str(self.path), bad.text)
        self.path.rmdir()
        for v in votes:
            self.assertEqual(
                (await self.client.put("/v1/feedback", json=v)).status_code, 200
            )
        self.assertEqual(summary(self.path)["actions"], {"decline": 1, "clarify": 1})
        self.assertEqual(
            (await self.client.get("/metrics")).json()["routes"]["/v1/feedback"][
                "statuses"
            ],
            {"200": 2, "500": 1},
        )


@unittest.skipUnless(os.getenv("NOMIC_GGUF"), "requires local Nomic weights")
class LocalServiceTests(AsyncTests):
    async def test_real_model_with_pinned_corpus(self):
        app = create_app()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            payload = {
                "question": "May a delete endpoint return a confirmation object with HTTP 204?"
            }
            result = await client.post("/v1/answers", json=payload)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["engine"], "clause-fusion")
            self.assertIn("response-status-code:60-60", result.json()["citations"])
            self.assertEqual(
                result.json(), (await client.post("/v1/answers", json=payload)).json()
            )


class WindowTests(unittest.TestCase):
    def test_percentiles_use_only_last_window_counts_keep_history(self):
        from fastapi_docs_qa.metrics import RouteStats

        stats = RouteStats()
        self.assertIsNone(stats.snapshot()["p95_ms"])
        stats.record(504, 30000)
        for t in range(1, 257):
            stats.record(200, t)
        self.assertEqual(
            stats.snapshot(),
            {
                "samples": 256,
                "statuses": {"200": 256, "504": 1},
                "p50_ms": 128,
                "p95_ms": 244,
            },
        )
