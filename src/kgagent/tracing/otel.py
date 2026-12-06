"""OpenTelemetry setup and span helpers.

Tracing is off until `setup_tracing()` is called, and stays off when
KGAGENT_TRACING=0. Spans go to an OTLP/HTTP endpoint (Jaeger, started with
`docker compose up jaeger`); the default is http://localhost:4318/v1/traces and
OTEL_EXPORTER_OTLP_TRACES_ENDPOINT overrides it.

Instrumented code only calls `span(...)` and `set_attributes(...)`. When tracing is
off these go to a no-op tracer, so they cost almost nothing and need no checks.
"""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Status, StatusCode

ROOT = Path(__file__).resolve().parents[3]
TRACER_NAME = "kgagent"
DEFAULT_ENDPOINT = "http://localhost:4318/v1/traces"
MAX_ATTRIBUTE_CHARS = 4000

_provider: TracerProvider | None = None
_tracer: trace.Tracer = trace.NoOpTracer()


def tracing_enabled() -> bool:
    load_dotenv(ROOT / ".env")
    return os.environ.get("KGAGENT_TRACING", "1").strip() != "0"


def _endpoint_reachable(endpoint: str, timeout_s: float = 1.0) -> bool:
    url = urlparse(endpoint)
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        with socket.create_connection((url.hostname or "localhost", port), timeout=timeout_s):
            return True
    except OSError:
        return False


def setup_tracing(service_name: str = "kgagent", exporter: SpanExporter | None = None) -> bool:
    """Install a tracer. Returns True if spans will be exported.

    With `exporter` given (tests), spans are exported synchronously to it. Otherwise
    they are batched to the OTLP endpoint. If that endpoint is not reachable, a single
    warning is printed and tracing stays off, so runs without Jaeger are not slowed
    down by failed exports.
    """
    global _provider, _tracer
    shutdown_tracing()
    if not tracing_enabled():
        return False
    if exporter is not None:
        processor: SimpleSpanProcessor | BatchSpanProcessor = SimpleSpanProcessor(exporter)
    else:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", DEFAULT_ENDPOINT)
        if not _endpoint_reachable(endpoint):
            print(
                f"tracing: no OTLP collector at {endpoint}; tracing off for this run "
                "(start one with `docker compose up -d jaeger`, or set KGAGENT_TRACING=0)",
                file=sys.stderr,
            )
            return False
        processor = BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
    _provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    _provider.add_span_processor(processor)
    _tracer = _provider.get_tracer(TRACER_NAME)
    return True


def shutdown_tracing() -> None:
    """Flush pending spans and return to the no-op tracer."""
    global _provider, _tracer
    if _provider is not None:
        _provider.shutdown()
    _provider = None
    _tracer = trace.NoOpTracer()


def _attribute_value(value: Any) -> str | bool | int | float | list[str] | None:
    """OTel attributes must be primitives or homogeneous lists; encode the rest as JSON."""
    if value is None:
        return None
    if isinstance(value, str):
        return value[:MAX_ATTRIBUTE_CHARS]
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, list | tuple | set) and all(isinstance(v, str) for v in value):
        return [v[:MAX_ATTRIBUTE_CHARS] for v in value]
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    text = json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    return text[:MAX_ATTRIBUTE_CHARS]


def set_attributes(span: Span, attributes: Mapping[str, Any]) -> None:
    """Set attributes, skipping None values and encoding non-primitive values."""
    if not span.is_recording():
        return
    for key, value in attributes.items():
        encoded = _attribute_value(value)
        if encoded is not None:
            span.set_attribute(key, encoded)


def mark_error(span: Span, description: str) -> None:
    span.set_status(Status(StatusCode.ERROR, description[:MAX_ATTRIBUTE_CHARS]))


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """Start a child span of the current span. Exceptions are recorded on it."""
    with _tracer.start_as_current_span(name) as current:
        if attributes:
            set_attributes(current, attributes)
        yield current
