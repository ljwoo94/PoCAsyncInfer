from __future__ import annotations

from collections import deque
from threading import Lock
from time import time


class MetricsRegistry:
    """Small in-process metrics store for PoC observability."""

    def __init__(self, latency_window: int = 256) -> None:
        self._lock = Lock()
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._latency: dict[str, deque[float]] = {}
        self._latency_window = latency_window
        self._started_at = time()

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    def observe_ms(self, name: str, value_ms: float) -> None:
        with self._lock:
            bucket = self._latency.setdefault(name, deque(maxlen=self._latency_window))
            bucket.append(value_ms)

    def snapshot(self) -> dict:
        with self._lock:
            lat_summary = {}
            for name, values in self._latency.items():
                if not values:
                    continue
                sorted_v = sorted(values)
                p95_idx = max(0, int(len(sorted_v) * 0.95) - 1)
                lat_summary[name] = {
                    "count": len(sorted_v),
                    "avg_ms": float(sum(sorted_v) / len(sorted_v)),
                    "p95_ms": float(sorted_v[p95_idx]),
                    "max_ms": float(sorted_v[-1]),
                }
            return {
                "uptime_s": time() - self._started_at,
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "latency": lat_summary,
            }
