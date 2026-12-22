"""Opt-in resource counters scoped to the current execution context."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from functools import wraps
from logging import getLogger
from time import perf_counter


@dataclass
class ResourceDiagnostics:
    qdrant_opens: int = 0
    sparse_opens: int = 0
    consistency_checks: int = 0
    consistency_seconds: float = 0.0
    consistency_reuses: int = 0


_CURRENT: ContextVar[ResourceDiagnostics | None] = ContextVar("resource_diagnostics", default=None)


@contextmanager
def capture_resources():
    counters = ResourceDiagnostics()
    token = _CURRENT.set(counters)
    try:
        yield counters
    finally:
        _CURRENT.reset(token)


@contextmanager
def log_resources():
    with capture_resources() as counters:
        try:
            yield
        finally:
            getLogger(__name__).info("resource_diagnostics %s", asdict(counters))


def record_resource(field: str) -> None:
    if (counters := _CURRENT.get()) is not None:
        setattr(counters, field, getattr(counters, field) + 1)


def measure_consistency(function):
    @wraps(function)
    def measured(*args, **kwargs):
        if (counters := _CURRENT.get()) is None:
            return function(*args, **kwargs)
        counters.consistency_checks += 1
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            counters.consistency_seconds += perf_counter() - start

    return measured
