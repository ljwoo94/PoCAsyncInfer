from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.domain.entities import ActionChunk, ActionRequest, CanonicalObservation, PrefixFeatures


class ObservationToOpenPIAdapterPort(Protocol):
    def to_openpi_dict(self, observation: CanonicalObservation) -> dict[str, Any]: ...


class VLMEncoderPort(Protocol):
    def encode_prefix(self, openpi_observation: dict[str, Any]) -> Any: ...


class ActionExpertPort(Protocol):
    def sample_actions_with_prefix(self, prefix_payload: Any, request: ActionRequest) -> tuple[Any, dict[str, Any]]: ...


class FeatureStorePort(Protocol):
    def next_version(self, robot_id: str) -> int: ...

    def put(self, item: PrefixFeatures) -> None: ...

    def get_latest(self, robot_id: str) -> PrefixFeatures | None: ...


class ActionPublishPort(Protocol):
    def publish(self, chunk: ActionChunk) -> None: ...


class ActionRequestPort(Protocol):
    def infer(self, request: ActionRequest) -> ActionChunk: ...


@dataclass(frozen=True)
class PrefixEnvelope:
    openpi_observation: dict[str, Any]
    encoded_prefix: Any
