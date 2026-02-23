from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
from fastapi import FastAPI

from src.adapters.cache.inmem.feature_store_inmem import InMemoryFeatureStore
from src.adapters.input.fastapi.router_action import build_action_router
from src.adapters.input.ros2.subscriber_node import ObservationIngressController
from src.adapters.input.ros2.timesync_window_builder import TimeSyncWindowBuilder
from src.adapters.model.openpi.openpi_async_model import OpenPIAsyncModelAdapter
from src.adapters.model.openpi.openpi_observation_adapter import OpenPICameraMapping, OpenPIObservationAdapter
from src.adapters.output.fastapi.response_mapper import ActionResponseMapper
from src.adapters.output.ros2.action_publisher_node import LoggingActionPublisher, NoopActionPublisher
from src.app.settings import RuntimeSettings
from src.domain.entities import CanonicalObservation
from src.domain.usecases.on_observation_window import OnObservationWindowUseCase
from src.domain.usecases.request_action_chunk import RequestActionChunkUseCase
from src.runtime.bus.queues import BoundedQueue, LatestOnlyQueue
from src.runtime.telemetry.metrics import MetricsRegistry
from src.runtime.workers.action_loop import ActionInferenceService, ActionWorker
from src.runtime.workers.vlm_loop import VLMWorker

logger = logging.getLogger(__name__)


class DummyPolicy:
    """Fallback policy to keep PoC runtime bootable without model artifacts."""

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(obs["state"], dtype=np.float32)
        action = np.zeros((1, state.shape[0]), dtype=np.float32)
        return {"state": state, "actions": action, "policy_timing": {"infer_ms": 0.0}}


@dataclass
class RuntimeContainer:
    app: FastAPI
    settings: RuntimeSettings
    metrics: MetricsRegistry
    observation_queue: LatestOnlyQueue[CanonicalObservation]
    ingress_controller: ObservationIngressController
    vlm_worker: VLMWorker
    action_worker: ActionWorker


def build_runtime(
    *,
    settings: RuntimeSettings | None = None,
    policy: Any | None = None,
    action_publisher: Any | None = None,
) -> RuntimeContainer:
    settings = settings or RuntimeSettings()
    policy = policy or DummyPolicy()

    metrics = MetricsRegistry()

    observation_queue: LatestOnlyQueue[CanonicalObservation] = LatestOnlyQueue(
        maxsize=max(1, settings.observation_queue_size)
    )
    action_job_queue = BoundedQueue(maxsize=max(1, settings.action_queue_size))

    camera_mapping = OpenPICameraMapping(
        base_0_rgb=settings.base_cam_key,
        left_wrist_0_rgb=settings.left_wrist_cam_key,
        right_wrist_0_rgb=settings.right_wrist_cam_key,
    )
    observation_adapter = OpenPIObservationAdapter(camera_mapping=camera_mapping)

    feature_store = InMemoryFeatureStore()
    model_adapter = OpenPIAsyncModelAdapter(policy)

    if settings.enable_ros2_action_publish:
        if action_publisher is not None:
            publishers = [action_publisher]
        else:
            logger.warning(
                "ENABLE_ROS2_ACTION_PUBLISH is true but no ROS2 publisher was injected. "
                "Using logging publisher for PoC fallback."
            )
            publishers = [LoggingActionPublisher()]
    else:
        publishers = [NoopActionPublisher()]

    vlm_usecase = OnObservationWindowUseCase(
        observation_adapter=observation_adapter,
        vlm_encoder=model_adapter,
        feature_store=feature_store,
    )
    action_usecase = RequestActionChunkUseCase(
        feature_store=feature_store,
        action_expert=model_adapter,
        action_publishers=publishers,
    )

    vlm_worker = VLMWorker(observation_queue=observation_queue, usecase=vlm_usecase, metrics=metrics)
    action_worker = ActionWorker(job_queue=action_job_queue, usecase=action_usecase, metrics=metrics)

    ingress_controller_placeholder: dict[str, ObservationIngressController] = {}

    def on_window_ready(observation: CanonicalObservation) -> None:
        observation_queue.put_latest(observation)

    builder = TimeSyncWindowBuilder(
        robot_id=settings.robot_id,
        required_camera_keys=tuple(settings.ingress_camera_keys),
        max_skew_ns=settings.timesync_max_skew_ms * 1_000_000,
        on_window_ready=on_window_ready,
    )
    ingress_controller = ObservationIngressController(builder=builder, output_queue=observation_queue)
    ingress_controller_placeholder["controller"] = ingress_controller

    action_service = ActionInferenceService(queue=action_job_queue)
    router = build_action_router(
        action_service=action_service,
        response_mapper=ActionResponseMapper(),
        metrics=metrics,
        default_max_feature_age_ms=settings.default_max_feature_age_ms,
    )

    app = FastAPI(title="Async Inference PoC", version="0.1.0")
    app.include_router(router)

    @app.on_event("startup")
    def _startup() -> None:
        logger.info("Starting async runtime workers")
        vlm_worker.start()
        action_worker.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        logger.info("Stopping async runtime workers")
        vlm_worker.stop()
        action_worker.stop()
        vlm_worker.join(timeout=1.0)
        action_worker.join(timeout=1.0)

    app.state.runtime = {
        "settings": settings,
        "metrics": metrics,
        "observation_queue": observation_queue,
        "ingress_controller": ingress_controller_placeholder["controller"],
        "vlm_worker": vlm_worker,
        "action_worker": action_worker,
    }

    return RuntimeContainer(
        app=app,
        settings=settings,
        metrics=metrics,
        observation_queue=observation_queue,
        ingress_controller=ingress_controller,
        vlm_worker=vlm_worker,
        action_worker=action_worker,
    )
