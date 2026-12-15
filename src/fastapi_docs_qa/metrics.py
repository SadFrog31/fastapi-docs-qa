"""Per-process HTTP statistics. Record only bounded labels and generated IDs."""

import json
import logging
import math
from collections import Counter, deque
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders

LOG = logging.getLogger("uvicorn.error.qa")
WINDOW = 256


class RouteStats:
    def __init__(self):
        self.statuses = Counter()
        self.latencies = deque(maxlen=WINDOW)

    def record(self, status, duration):
        self.statuses[str(status)] += 1
        self.latencies.append(duration)

    def snapshot(self):
        ordered = sorted(self.latencies)

        def percentile(p):
            return (
                round(ordered[math.ceil(p * len(ordered)) - 1], 3) if ordered else None
            )

        return {
            "statuses": dict(self.statuses),
            "samples": len(ordered),
            "p50_ms": percentile(0.5),
            "p95_ms": percentile(0.95),
        }


class Metrics:
    def __init__(self, engine, startup_ms):
        self.engine = engine
        self.startup_ms = round(startup_ms, 3)
        self.routes = {
            route: RouteStats()
            for route in ("/v1/answers", "/v1/search", "/v1/feedback")
        }
        self.actions = Counter()

    def snapshot(self, busy):
        return {
            "engine": self.engine,
            "startup_ms": self.startup_ms,
            "busy": busy,
            "actions": dict(self.actions),
            "routes": {name: stats.snapshot() for name, stats in self.routes.items()},
        }


class Observe:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = perf_counter()
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            elapsed = (perf_counter() - started) * 1000
            route = getattr(scope.get("route"), "path", "unknown")
            metrics = scope["app"].state.metrics
            action = scope.get("state", {}).get("action") if status == 200 else None
            if route in metrics.routes:
                metrics.routes[route].record(status, elapsed)
                if action:
                    metrics.actions[action] += 1
            if route not in ("/health", "/ready", "/metrics") or status >= 400:
                LOG.info(
                    json.dumps(
                        {
                            "request_id": request_id,
                            "route": route,
                            "status": status,
                            "engine": metrics.engine,
                            "action": action,
                            "duration_ms": round(elapsed, 3),
                        }
                    )
                )
