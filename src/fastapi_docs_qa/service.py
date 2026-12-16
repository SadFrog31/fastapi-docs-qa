"""Local FastAPI tutorial search and cited answers."""

import asyncio
import json
import math
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException

from . import feedback
from .answer import DENSE_DEFAULT, bind_model, generate, guided
from .evaluation import SOURCE, contains, span
from .hybrid import CLAUSE_FUSION, canonical
from .metrics import Metrics, Observe
from .retrieval import build, search_results
from .verify import Verified

RECENT_LIMIT = 256


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=512)


class Search(Question):
    k: int = Field(default=5, ge=1, le=100)


class Source(BaseModel):
    version: str = SOURCE["version"]
    commit: str = SOURCE["commit"]
    engine: Literal["bm25", "clause-fusion"]


class Hit(BaseModel):
    ref: str
    url: str
    heading: str
    text: str


class Results(Source):
    hits: list[Hit]


class Preview(Hit):
    line_index: int = Field(
        ge=0,
        description="Zero-based position of the cited line in the cleaned passage.",
    )


class Answer(Source):
    action: Literal["answer", "decline", "clarify"]
    text: str
    citations: list[str]
    links: list[str]
    sources: list[Preview]


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    rating: Literal["helpful", "unhelpful"]
    reason: (
        Literal["incorrect", "incomplete", "wrong_source", "wrong_action", "unclear"]
        | None
    ) = None


class Vote(Receipt):
    response_id: str = Field(pattern="^[0-9a-f]{32}$")

    @model_validator(mode="after")
    def check_reason(self):
        if self.reason and self.rating != "unhelpful":
            raise ValueError("Only negative ratings accept a reason.")
        return self


class Error(BaseModel):
    code: str
    message: str


class Failure(BaseModel):
    error: Error


ERRORS: dict[int | str, dict[str, Any]] = {
    status: {"model": Failure, "description": description}
    for status, description in (
        (400, "Malformed request body"),
        (422, "Invalid request"),
        (500, "Processing failed"),
        (503, "Unavailable or busy"),
        (504, "Processing timed out"),
    )
}


def failure(status, code, message):
    return JSONResponse(
        {"error": {"code": code, "message": message}},
        status_code=status,
        headers={"Retry-After": "1"} if status == 503 else None,
    )


class Worker:
    def __init__(self, engine):
        self.engine = engine
        self.index = build(engine, "context")
        # QA_VERIFY=1 adds the local-model evidence check (experimental, needs Ollama).
        verify = os.environ.get("QA_VERIFY") == "1"
        selector = (
            (Verified if verify else DENSE_DEFAULT)
            if engine == CLAUSE_FUSION
            else guided
        )
        self.model = bind_model(self.index, selector)
        self.passages = {p.ref: p for p in self.index.rows}

    def run(self, payload):
        if isinstance(payload, Search):
            return Results.model_validate(
                {
                    "engine": self.engine,
                    "hits": search_results(self.index, payload.question, payload.k),
                }
            )
        refs = self.index.search(payload.question, 5)
        hits = [self.passages[r] for r in refs]
        result = generate(payload.question, hits, self.model)
        if result["action"] == "error":
            raise RuntimeError("Generation failed")
        sources = []
        for ref, url in zip(result["citations"], result["links"], strict=True):
            hit = next(p for p in hits if contains(p.ref, ref))
            _, number, _ = span(ref)
            position = next(
                i for i, (n, _) in enumerate(hit.source_lines) if n == number
            )
            sources.append(
                Preview(
                    ref=ref,
                    url=url,
                    heading=hit.heading,
                    text=hit.text,
                    line_index=position,
                )
            )
        return Answer(engine=self.engine, sources=sources, **result)

    def close(self):
        # Clause fusion wraps BM25; the BM25 index owns the SQLite connection.
        lexical = cast(Any, getattr(self.index, "lexical", self.index))
        lexical.db.close()


def create_app(
    engine=CLAUSE_FUSION, *, timeout: float = 30, feedback_path=feedback.DEFAULT_DB
):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("QA_TIMEOUT_SECONDS must be positive and finite")
    engine = canonical(engine)
    if engine not in (CLAUSE_FUSION, "bm25"):
        raise ValueError("QA_ENGINE must be clause-fusion or bm25")

    @asynccontextmanager
    async def lifespan(app):
        # SQLite and the model cache belong to the same worker for their lifetime.
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            started = perf_counter()
            worker = await loop.run_in_executor(pool, Worker, engine)
            app.state.metrics = Metrics(engine, (perf_counter() - started) * 1000)
            app.state.active = None
            app.state.recent = OrderedDict()
            app.state.backend = (pool, worker)
            try:
                yield
            finally:
                app.state.backend = None
                app.state.recent.clear()
                await loop.run_in_executor(pool, worker.close)

    app = FastAPI(title="FastAPI Docs QA", version="1.0.0", lifespan=lifespan)
    app.state.backend = None

    app.state.metrics = Metrics(engine, 0)
    app.state.active = None
    app.add_middleware(Observe)

    def busy():
        active = app.state.active
        return active is not None and not active.done()

    @app.get("/metrics")
    async def metrics():
        """Per-process counts and latency percentiles over the last 256 requests per route."""
        return app.state.metrics.snapshot(busy())

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code, message = {
            400: ("bad_request", "Unable to parse the request body."),
            404: ("not_found", "Unknown route."),
            405: ("method_not_allowed", "Unsupported HTTP method."),
        }.get(exc.status_code, ("http_error", "Request failed."))
        response = failure(exc.status_code, code, message)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        if request.url.path == "/v1/feedback":
            return failure(
                422,
                "invalid_feedback",
                "Supply the response ID, rating and an optional reason for negative feedback.",
            )
        return failure(
            422,
            "invalid_request",
            "Supply a question of 1–512 characters. Search accepts an optional integer k from 1 to 100. No other fields are allowed.",
        )

    web = Path(__file__).with_name("webui")
    assets = {
        "app.js": "text/javascript",
        "style.css": "text/css",
        "book.svg": "image/svg+xml",
    }
    files = {name: (web / name).read_bytes() for name in (*assets, "index.html")}

    @app.get("/", include_in_schema=False)
    async def home():
        return Response(
            files["index.html"],
            media_type="text/html",
            headers={
                "Content-Security-Policy": "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; object-src 'none'; form-action 'self'",
                "Cache-Control": "no-cache",
            },
        )

    @app.get("/assets/{name}", include_in_schema=False)
    async def asset(name: str):
        if name not in assets:
            raise HTTPException(status_code=404)
        return Response(
            files[name],
            media_type=assets[name],
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"},
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready", response_model=Source, responses={503: ERRORS[503]})
    async def ready():
        if app.state.backend is None:
            return failure(503, "not_ready", "Index unavailable.")
        return Source(engine=engine)

    async def dispatch(payload, handler=None):
        if app.state.backend is None:
            return failure(503, "not_ready", "Index unavailable.")
        pool, worker = app.state.backend
        # No await between checking and reserving the only slot. A timeout or
        # disconnected caller cannot free it while the CPU is still working.
        if busy():
            return failure(503, "busy", "Worker busy. Retry later.")
        task = asyncio.get_running_loop().run_in_executor(
            pool, handler or worker.run, payload
        )
        app.state.active = task
        task.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        done, _ = await asyncio.wait([task], timeout=timeout)
        if not done:
            return failure(504, "timeout", "Processing exceeded the deadline.")
        if task.exception() is not None:
            return failure(500, "processing_failed", "Unable to process the question.")
        return task.result()

    @app.post("/v1/search", response_model=Results, responses=ERRORS)
    async def search(payload: Search):
        """Return ranked passages from the pinned tutorial with source links."""
        return await dispatch(payload)

    @app.post("/v1/answers", response_model=Answer, responses=ERRORS)
    async def answers(payload: Question, request: Request):
        """Answer, decline or clarify. Citation numbers index the links starting at 1."""
        result = await dispatch(payload)
        if isinstance(result, Answer):
            request.state.action = result.action
            recent = app.state.recent
            recent[request.state.request_id] = (
                result.engine,
                result.commit,
                result.action,
                json.dumps(result.citations),
            )
            if len(recent) > RECENT_LIMIT:
                recent.popitem(last=False)
        return result

    @app.put(
        "/v1/feedback",
        response_model=Receipt,
        responses={
            **ERRORS,
            404: {"model": Failure, "description": "Unknown or expired response"},
        },
    )
    async def rate(payload: Vote):
        """Set a rating using X-Request-ID from one of the last 256 answer responses."""
        if app.state.backend is None:
            return failure(503, "not_ready", "Index unavailable.")
        context = app.state.recent.get(payload.response_id)
        if context is None:
            return failure(
                404,
                "unknown_response",
                "Response unavailable. Ask the question again to rate it.",
            )
        return await dispatch(payload, partial(feedback.save, feedback_path, context))

    return app


app = create_app(
    os.getenv("QA_ENGINE", CLAUSE_FUSION),
    timeout=float(os.getenv("QA_TIMEOUT_SECONDS", "30")),
)
