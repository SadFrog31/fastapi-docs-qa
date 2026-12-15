import http.client
import json
import os
import subprocess
import unittest
from unittest.mock import Mock, patch

from fastapi_docs_qa import ollama

LOCAL = {"name": ollama.MODEL, "digest": ollama.DIGEST, "details": {"format": "gguf"}}


def completed(code=0, out=b"{}"):
    return subprocess.CompletedProcess([], code, stdout=out, stderr=b"")


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=False))
        os.environ.pop("QA_OLLAMA_TRANSPORT", None)

    def test_unknown_transport_is_rejected(self):
        os.environ["QA_OLLAMA_TRANSPORT"] = "remote"
        with self.assertRaises(ollama.OllamaError) as caught:
            ollama.request("/api/version")
        self.assertEqual(caught.exception.code, "invalid_transport")

    def test_direct_uses_loopback_with_metadata_timeout(self):
        with patch("http.client.HTTPConnection") as factory:
            reply = factory.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'{"version": "1"}'
            self.assertEqual(ollama.request("/api/version"), {"version": "1"})
        factory.assert_called_once_with("127.0.0.1", 11434, timeout=5)
        factory.return_value.request.assert_called_once_with("GET", "/api/version")
        factory.return_value.close.assert_called_once()

    def test_direct_posts_json_with_generation_timeout(self):
        with patch("http.client.HTTPConnection") as factory:
            reply = factory.return_value.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b"{}"
            ollama.request("/api/chat", {"a": 1})
        factory.assert_called_once_with("127.0.0.1", 11434, timeout=120)
        method, path, body, _ = factory.return_value.request.call_args.args
        self.assertEqual(
            (method, path, json.loads(body)), ("POST", "/api/chat", {"a": 1})
        )

    def test_direct_failures_map_to_codes(self):
        cases = [
            (Mock(status=500), "request_failed"),
            (TimeoutError(), "timeout"),
            (ConnectionRefusedError(), "transport_unavailable"),
            (http.client.BadStatusLine("x"), "invalid_response"),
        ]
        for outcome, code in cases:
            with (
                self.subTest(code=code),
                patch("http.client.HTTPConnection") as factory,
            ):
                if isinstance(outcome, Exception):
                    factory.return_value.getresponse.side_effect = outcome
                else:
                    factory.return_value.getresponse.return_value = outcome
                with self.assertRaises(ollama.OllamaError) as caught:
                    ollama.request("/api/tags")
                self.assertEqual(caught.exception.code, code)
                factory.return_value.close.assert_called_once()

    def test_oversized_and_invalid_bodies_are_rejected(self):
        for body in (b"x" * (ollama.LIMIT + 1), b"not json", b"[1]"):
            with self.subTest(size=len(body)), patch("http.client.HTTPConnection") as f:
                reply = f.return_value.getresponse.return_value
                reply.status = 200
                reply.read.return_value = body
                with self.assertRaises(ollama.OllamaError) as caught:
                    ollama.request("/api/tags")
                self.assertEqual(caught.exception.code, "invalid_response")

    def test_windows_curl_stays_on_loopback_and_sends_body_on_stdin(self):
        os.environ["QA_OLLAMA_TRANSPORT"] = "windows"
        with patch("subprocess.run", return_value=completed(out=b'{"ok": 1}')) as run:
            self.assertEqual(ollama.request("/api/chat", {"q": "x"}), {"ok": 1})
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], ollama.CURL)
        self.assertEqual(cmd[-1], "http://127.0.0.1:11434/api/chat")
        self.assertIn("--noproxy", cmd)
        self.assertIn("--fail", cmd)
        self.assertEqual(cmd[cmd.index("--max-time") + 1], "120")
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), {"q": "x"})

    def test_windows_failures_map_to_codes(self):
        os.environ["QA_OLLAMA_TRANSPORT"] = "windows"
        cases = [
            (completed(28), "timeout"),
            (completed(7), "transport_unavailable"),
            (completed(22), "request_failed"),
            (subprocess.TimeoutExpired("curl", 7), "timeout"),
            (FileNotFoundError(), "transport_unavailable"),
        ]
        for outcome, code in cases:
            run = Mock(
                side_effect=outcome if isinstance(outcome, Exception) else None,
                return_value=outcome,
            )
            with self.subTest(code=code), patch("subprocess.run", run):
                with self.assertRaises(ollama.OllamaError) as caught:
                    ollama.request("/api/version")
                self.assertEqual(caught.exception.code, code)


class ModelTests(unittest.TestCase):
    def test_pinned_local_model_passes(self):
        ollama.verify_model({"models": [LOCAL]})

    def test_model_rules(self):
        cases = [
            ({"models": []}, "model_unavailable"),
            (
                {"models": [{**LOCAL, "remote_host": "https://example"}]},
                "model_unavailable",
            ),
            ({"models": [{**LOCAL, "remote_model": "qwen"}]}, "model_unavailable"),
            (
                {"models": [{**LOCAL, "details": {"format": "safetensors"}}]},
                "model_unavailable",
            ),
            ({"models": [{**LOCAL, "digest": "0" * 64}]}, "digest_mismatch"),
            ({}, "invalid_response"),
        ]
        for tags, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(ollama.OllamaError) as caught:
                    ollama.verify_model(tags)
                self.assertEqual(caught.exception.code, code)

    def test_chat_checks_the_model_before_generating(self):
        with (
            patch.object(
                ollama,
                "request",
                side_effect=[{"models": [{**LOCAL, "digest": "1" * 64}]}],
            ) as request,
            self.assertRaises(ollama.OllamaError),
        ):
            ollama.chat([], options={})
        self.assertEqual(request.call_count, 1)

    def test_chat_requires_a_complete_message(self):
        for reply in ({"done": False, "message": {"content": "{}"}}, {"done": True}):
            with (
                self.subTest(reply=reply),
                patch.object(
                    ollama, "request", side_effect=[{"models": [LOCAL]}, reply]
                ),
            ):
                with self.assertRaises(ollama.OllamaError) as caught:
                    ollama.chat([], options={})
                self.assertEqual(caught.exception.code, "invalid_response")

    def test_errors_are_value_errors_with_fixed_codes(self):
        self.assertTrue(issubclass(ollama.OllamaError, ValueError))
        with self.assertRaises(AssertionError):
            ollama.OllamaError("raw provider text")
