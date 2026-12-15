import importlib.util
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if not find_spec("fastapi") or not find_spec("httpx"):
    raise unittest.SkipTest("Install the service and test extras")

from fastapi.testclient import TestClient

from fastapi_docs_qa.service import create_app
from tests.test_service import index

spec = importlib.util.spec_from_file_location(
    "live_check", Path(__file__).parents[1] / "scripts" / "live_check.py"
)
assert spec and spec.loader
live_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_check)

QUESTION = "Which model handles the request body?"


def testclient_send(client):
    def send(method, path, body=None, content_type="application/json"):
        response = client.request(
            method,
            path,
            content=body,
            headers={"Content-Type": content_type} if body is not None else {},
        )
        return response.status_code, dict(response.headers), response.content

    return send


class LiveCheckTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch("fastapi_docs_qa.service.build", side_effect=lambda *_: index())
        )
        self.client = self.enterContext(TestClient(create_app("bm25", timeout=5)))
        self.send = testclient_send(self.client)

    def test_all_checks_pass_against_the_real_app(self):
        results = live_check.run(self.send, "bm25", QUESTION)
        failed = [r for r in results if not r.ok]
        self.assertEqual(failed, [], failed)
        names = {r.name for r in results}
        for expected in (
            "health",
            "ready engine",
            "search",
            "answer alignment",
            "request id",
            "metrics count",
            "invalid encoding 400",
            "invalid json 422",
            "long question 422",
            "k over 100 422",
            "extra field 422",
            "unknown feedback 404",
            "unknown route 404",
        ):
            self.assertIn(expected, names)

    def test_wrong_engine_fails_and_sets_exit_code(self):
        results = live_check.run(self.send, "clause-fusion", QUESTION)
        bad = {r.name for r in results if not r.ok}
        self.assertEqual(bad, {"ready engine", "search", "answer alignment"})
        self.assertEqual(live_check.exit_code(results), 1)
        self.assertEqual(
            live_check.exit_code(live_check.run(self.send, "bm25", QUESTION)), 0
        )

    def test_answer_rows_never_post_real_feedback(self):
        calls = []

        def spy(method, path, body=None, content_type="application/json"):
            calls.append((method, path, body))
            return self.send(method, path, body, content_type)

        live_check.run(spy, "bm25", QUESTION)
        feedback = [json.loads(b) for _, p, b in calls if p == "/v1/feedback"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["response_id"], "0" * 32)  # unknown on purpose


class LogCheckTests(unittest.TestCase):
    def test_logs_need_the_request_id_and_never_the_question(self):
        rid = "a" * 32
        line = json.dumps({"request_id": rid, "route": "/v1/answers", "status": 200})
        self.assertTrue(live_check.check_logs(line, rid, QUESTION).ok)
        self.assertFalse(live_check.check_logs(line, "b" * 32, QUESTION).ok)
        leaked = line + "\n" + QUESTION
        self.assertFalse(live_check.check_logs(leaked, rid, QUESTION).ok)


if __name__ == "__main__":
    unittest.main()
