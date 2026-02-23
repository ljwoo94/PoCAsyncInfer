from __future__ import annotations

import logging
import queue
from threading import Event, Thread
from time import monotonic

from src.domain.entities import CanonicalObservation
from src.domain.usecases.on_observation_window import OnObservationWindowUseCase
from src.runtime.bus.queues import LatestOnlyQueue
from src.runtime.telemetry.metrics import MetricsRegistry

logger = logging.getLogger(__name__)


class VLMWorker(Thread):
    """Consumes synced observations and updates versioned prefix cache."""

    def __init__(
        self,
        *,
        observation_queue: LatestOnlyQueue[CanonicalObservation],
        usecase: OnObservationWindowUseCase,
        metrics: MetricsRegistry,
    ) -> None:
        super().__init__(daemon=True, name="vlm-worker")
        self._queue = observation_queue
        self._usecase = usecase
        self._metrics = metrics
        self._stop = Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        logger.info("VLM worker started")
        while not self._stop.is_set():
            try:
                obs = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            start = monotonic()
            try:
                item = self._usecase.execute(obs)
                self._metrics.inc("vlm.feature_updates")
                self._metrics.set_gauge("vlm.latest_feature_version", float(item.version))
            except Exception:
                logger.exception("Failed to update prefix features")
                self._metrics.inc("vlm.errors")
            finally:
                self._metrics.observe_ms("vlm.loop_ms", (monotonic() - start) * 1000.0)
                self._metrics.set_gauge("vlm.queue_depth", float(self._queue.qsize()))
