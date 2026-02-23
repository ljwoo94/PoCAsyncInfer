from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import logging
import queue
from threading import Event, Thread
from time import monotonic

from src.domain.entities import ActionChunk, ActionRequest
from src.domain.usecases.request_action_chunk import RequestActionChunkUseCase
from src.runtime.bus.queues import BoundedQueue
from src.runtime.telemetry.metrics import MetricsRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActionJob:
    request: ActionRequest
    future: Future[ActionChunk]


class ActionWorker(Thread):
    """Serializes action inference on dedicated worker thread."""

    def __init__(
        self,
        *,
        job_queue: BoundedQueue[ActionJob],
        usecase: RequestActionChunkUseCase,
        metrics: MetricsRegistry,
    ) -> None:
        super().__init__(daemon=True, name="action-worker")
        self._queue = job_queue
        self._usecase = usecase
        self._metrics = metrics
        self._stop = Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        logger.info("Action worker started")
        while not self._stop.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            start = monotonic()
            try:
                chunk = self._usecase.execute(job.request)
                job.future.set_result(chunk)
                self._metrics.inc("action.success")
            except Exception as exc:
                job.future.set_exception(exc)
                self._metrics.inc("action.errors")
            finally:
                self._metrics.observe_ms("action.loop_ms", (monotonic() - start) * 1000.0)
                self._metrics.set_gauge("action.queue_depth", float(self._queue.qsize()))


class ActionInferenceService:
    """Sync facade used by FastAPI route; internally executes via ActionWorker queue."""

    def __init__(self, *, queue: BoundedQueue[ActionJob]) -> None:
        self._queue = queue

    def infer(self, request: ActionRequest) -> ActionChunk:
        future: Future[ActionChunk] = Future()
        self._queue.put(ActionJob(request=request, future=future), timeout=max(0.001, request.timeout_ms / 1000.0))
        return future.result(timeout=max(0.001, request.timeout_ms / 1000.0))
