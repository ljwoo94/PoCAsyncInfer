from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from poc.backends import AsyncInferenceBackend, ParsedObservation
from poc.schemas import ActRequest


@dataclass
class InferenceJob:
    request: ActRequest
    parsed_observation: ParsedObservation
    future: Future
    enqueued_at: float = field(default_factory=time.perf_counter)
    vlm_started_at: float = 0.0
    vlm_finished_at: float = 0.0
    expert_started_at: float = 0.0
    expert_finished_at: float = 0.0


@dataclass
class PrefixItem:
    job: InferenceJob
    context: Any
    ready_event: torch.cuda.Event | None


class AsyncPI0Engine:
    """
    Two-stage async inference engine:
    1) VLM stage -> produces prefix context / KV cache
    2) Action expert stage -> denoises to action chunk
    """

    def __init__(self, backend: AsyncInferenceBackend, *, max_queue_size: int = 128):
        self.backend = backend
        self._vlm_queue: queue.Queue[InferenceJob | None] = queue.Queue(maxsize=max_queue_size)
        self._expert_queue: queue.Queue[PrefixItem | None] = queue.Queue(maxsize=max_queue_size)
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

        self._cuda_enabled = torch.cuda.is_available() and str(self.backend.device).startswith("cuda")
        self._vlm_stream = torch.cuda.Stream(device=self.backend.device) if self._cuda_enabled else None
        self._expert_stream = torch.cuda.Stream(device=self.backend.device) if self._cuda_enabled else None

    def start(self) -> None:
        if self._threads:
            return
        self._threads = [
            threading.Thread(target=self._vlm_worker, name="vlm-worker", daemon=True),
            threading.Thread(target=self._expert_worker, name="expert-worker", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        if not self._threads:
            return
        self._stop_event.set()
        self._vlm_queue.put(None)
        self._expert_queue.put(None)
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads.clear()

    @property
    def queue_depth(self) -> dict[str, int]:
        return {
            "vlm_queue": self._vlm_queue.qsize(),
            "expert_queue": self._expert_queue.qsize(),
        }

    def submit(self, request: ActRequest, parsed_observation: ParsedObservation) -> Future:
        future: Future = Future()
        job = InferenceJob(request=request, parsed_observation=parsed_observation, future=future)
        self._vlm_queue.put(job)
        return future

    def _vlm_worker(self) -> None:
        while not self._stop_event.is_set():
            job = self._vlm_queue.get()
            if job is None:
                self._vlm_queue.task_done()
                return

            try:
                job.vlm_started_at = time.perf_counter()
                context = self.backend.run_vlm_stage(job.parsed_observation, stream=self._vlm_stream)
                ready_event = None
                if self._cuda_enabled and self._vlm_stream is not None:
                    ready_event = torch.cuda.Event()
                    ready_event.record(self._vlm_stream)
                job.vlm_finished_at = time.perf_counter()
                self._expert_queue.put(PrefixItem(job=job, context=context, ready_event=ready_event))
            except Exception as exc:  # pragma: no cover - runtime path
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._vlm_queue.task_done()

    def _expert_worker(self) -> None:
        while not self._stop_event.is_set():
            item = self._expert_queue.get()
            if item is None:
                self._expert_queue.task_done()
                return

            job = item.job
            try:
                if self._cuda_enabled and item.ready_event is not None and self._expert_stream is not None:
                    self._expert_stream.wait_event(item.ready_event)

                job.expert_started_at = time.perf_counter()
                actions = self.backend.run_expert_stage(
                    item.context,
                    steps=job.request.steps,
                    stream=self._expert_stream,
                )
                if self._cuda_enabled and self._expert_stream is not None:
                    self._expert_stream.synchronize()
                job.expert_finished_at = time.perf_counter()

                if not isinstance(actions, np.ndarray):
                    actions = np.asarray(actions, dtype=np.float32)

                timings_ms = {
                    "queue_wait": (job.vlm_started_at - job.enqueued_at) * 1000.0,
                    "vlm_stage": (job.vlm_finished_at - job.vlm_started_at) * 1000.0,
                    "expert_stage": (job.expert_finished_at - job.expert_started_at) * 1000.0,
                    "total": (job.expert_finished_at - job.enqueued_at) * 1000.0,
                }
                result = {
                    "action": actions.tolist(),
                    "request_id": job.request.request_id or f"req-{int(job.enqueued_at * 1e6)}",
                    "session_id": job.request.session_id,
                    "timings_ms": timings_ms,
                }
                if not job.future.done():
                    job.future.set_result(result)
            except Exception as exc:  # pragma: no cover - runtime path
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                self._expert_queue.task_done()

