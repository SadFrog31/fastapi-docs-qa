"""Local Ollama client: loopback only, pinned model, bounded and typed failures.

Ollama may run on the Windows host while this code runs in WSL, where
127.0.0.1 does not reach it. `QA_OLLAMA_TRANSPORT=windows` sends the same
loopback request through the Windows curl binary instead. There is no
fallback between transports and no remote host.
"""

import argparse
import http.client
import json
import os
import subprocess
from typing import Any

MODEL = "qwen3.5:9b"
# Digest of the local Q4_K_M GGUF verified on 2026-12-15. Tags are mutable,
# so a different digest under the same tag is rejected.
DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
HOST, PORT = "127.0.0.1", 11434
CURL = "/mnt/c/Windows/System32/curl.exe"
LIMIT = 8 * 1024 * 1024
METADATA_TIMEOUT = 5
GENERATE_TIMEOUT = 120
TRANSPORTS = ("direct", "windows")
CODES = frozenset(
    {
        "invalid_transport",
        "transport_unavailable",
        "timeout",
        "request_failed",
        "invalid_response",
        "model_unavailable",
        "digest_mismatch",
    }
)


class OllamaError(ValueError):
    """A fixed failure code; raw provider output never crosses this boundary."""

    def __init__(self, code):
        assert code in CODES, code
        super().__init__(code)
        self.code = code


def transport():
    name = os.environ.get("QA_OLLAMA_TRANSPORT", "direct")
    if name not in TRANSPORTS:
        raise OllamaError("invalid_transport")
    return name


def _direct(path, payload, timeout):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
            )
        reply = conn.getresponse()
        if reply.status != 200:
            raise OllamaError("request_failed")
        body = reply.read(LIMIT + 1)
    except TimeoutError:
        raise OllamaError("timeout") from None
    except OSError:
        raise OllamaError("transport_unavailable") from None
    except http.client.HTTPException:
        raise OllamaError("invalid_response") from None
    finally:
        conn.close()
    return body


def _windows(path, payload, timeout):
    cmd = [CURL, "-q", "--noproxy", "*", "--fail", "--silent"]
    cmd += ["--max-time", str(timeout), "--max-filesize", str(LIMIT)]
    if payload is not None:
        cmd += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
    try:
        result = subprocess.run(
            [*cmd, f"http://{HOST}:{PORT}{path}"],
            input=json.dumps(payload).encode() if payload is not None else None,
            capture_output=True,
            timeout=timeout + 2,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise OllamaError("timeout") from None
    except OSError:
        raise OllamaError("transport_unavailable") from None
    if result.returncode == 28:
        raise OllamaError("timeout")
    if result.returncode == 7:
        raise OllamaError("transport_unavailable")
    if result.returncode:
        raise OllamaError("request_failed")
    return result.stdout


def request(path, payload=None) -> dict[str, Any]:
    send = _windows if transport() == "windows" else _direct
    timeout = METADATA_TIMEOUT if payload is None else GENERATE_TIMEOUT
    body = send(path, payload, timeout)
    if len(body) > LIMIT:
        raise OllamaError("invalid_response")
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise OllamaError("invalid_response") from None
    if not isinstance(data, dict):
        raise OllamaError("invalid_response")
    return data


def verify_model(tags):
    """Require the pinned tag as a local GGUF with the pinned digest."""
    models = tags.get("models")
    if not isinstance(models, list):
        raise OllamaError("invalid_response")
    match = [m for m in models if isinstance(m, dict) and m.get("name") == MODEL]
    local = [
        m
        for m in match
        if not m.get("remote_host")
        and not m.get("remote_model")
        and isinstance(m.get("details"), dict)
        and m["details"].get("format") == "gguf"
    ]
    if not local:
        raise OllamaError("model_unavailable")
    if local[0].get("digest") != DIGEST:
        raise OllamaError("digest_mismatch")


def check():
    """Metadata only: version, transport and the pinned model. No generation."""
    version = request("/api/version").get("version")
    verify_model(request("/api/tags"))
    return {
        "transport": transport(),
        "ollama": version if isinstance(version, str) else None,
        "model": MODEL,
        "digest": DIGEST[:12],
        "ok": True,
    }


def chat(messages, *, options, response_format: str | dict = "json"):
    """Verify the pinned model, then return the assistant message content."""
    verify_model(request("/api/tags"))
    result = request(
        "/api/chat",
        {
            "model": MODEL,
            "stream": False,
            "think": False,
            "format": response_format,
            "options": options,
            "messages": messages,
        },
    )
    message = result.get("message")
    if result.get("done") is not True:
        raise OllamaError("invalid_response")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise OllamaError("invalid_response")
    return message["content"]


def main():
    parser = argparse.ArgumentParser(description="Check the local Ollama model.")
    parser.add_argument("command", choices=["check"])
    parser.parse_args()
    try:
        report = check()
    except OllamaError as exc:
        report = {
            "transport": os.environ.get("QA_OLLAMA_TRANSPORT", "direct"),
            "ok": False,
            "error": exc.code,
        }
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)
