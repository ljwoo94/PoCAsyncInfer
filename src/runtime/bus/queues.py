from __future__ import annotations

import queue
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestOnlyQueue(Generic[T]):
    """Bounded queue that always keeps the most recent item under pressure."""

    def __init__(self, maxsize: int = 1) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)
        self._lock = Lock()

    def put_latest(self, item: T) -> None:
        with self._lock:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put_nowait(item)

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(timeout=timeout)

    def qsize(self) -> int:
        return self._queue.qsize()


class BoundedQueue(Generic[T]):
    def __init__(self, maxsize: int) -> None:
        self._queue: queue.Queue[T] = queue.Queue(maxsize=maxsize)

    def put(self, item: T, timeout: float | None = None) -> None:
        self._queue.put(item, timeout=timeout)

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(timeout=timeout)

    def qsize(self) -> int:
        return self._queue.qsize()
