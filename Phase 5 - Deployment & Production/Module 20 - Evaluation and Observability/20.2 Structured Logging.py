# 20.2 Structured Logging
import json
import logging
import sys
import time
import uuid
from typing import Any, Callable

from fastapi import Request, Response


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for log aggregators (Datadog, CloudWatch, etc.)."""

    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)

        skip = {
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "name",
            "message",
            "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                base[k] = v
        return json.dumps(base)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


log = logging.getLogger("ai_backend")


async def log_requests(request: Request, call_next: Callable) -> Response:
    """FastAPI HTTP middleware for structured request/response logging."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    log.info(
        "Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "latency_ms": elapsed,
        },
    )
    return response


if __name__ == "__main__":
    configure_logging("INFO")
    log.info("LLM request completed", extra={"model": "openrouter", "tokens": 250})
