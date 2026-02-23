from __future__ import annotations

from dataclasses import dataclass
import logging
from time import monotonic
from typing import Any

import numpy as np

from src.domain.entities import ActionRequest
from src.domain.errors import ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenPIPrefixPayload:
    mode: str
    encoded_prefix: Any
    obs_context: dict[str, Any]


class OpenPIAsyncModelAdapter:
    """Bridges low-frequency prefix stage and high-frequency action stage.

    If model split APIs are unavailable, it falls back to Policy.infer with cached
    observation context and request state.
    """

    def __init__(self, policy: Any) -> None:
        self._policy = policy
        model = getattr(policy, "_model", None)
        self._has_split = bool(
            model is not None
            and hasattr(model, "encode_prefix")
            and hasattr(model, "sample_actions_with_prefix")
        )

    def encode_prefix(self, openpi_observation: dict[str, Any]) -> OpenPIPrefixPayload:
        obs_context = {k: v for k, v in openpi_observation.items() if k != "state"}

        if self._has_split:
            encoded_prefix = self._policy._model.encode_prefix(openpi_observation)  # noqa: SLF001
            return OpenPIPrefixPayload(
                mode="split",
                encoded_prefix=encoded_prefix,
                obs_context=obs_context,
            )

        return OpenPIPrefixPayload(
            mode="fallback_policy_infer",
            encoded_prefix=None,
            obs_context=obs_context,
        )

    def sample_actions_with_prefix(
        self,
        prefix_payload: OpenPIPrefixPayload,
        request: ActionRequest,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        state = np.asarray(request.state, dtype=np.float32)
        if state.ndim != 1:
            raise ValidationError(f"state must be rank-1 float32. Got shape={state.shape}")

        if prefix_payload.mode == "split" and prefix_payload.encoded_prefix is not None:
            start = monotonic()
            action = self._policy._model.sample_actions_with_prefix(  # noqa: SLF001
                prefix_payload.encoded_prefix,
                state=state,
                num_steps=request.num_steps,
            )
            latency_ms = (monotonic() - start) * 1000.0
            return np.asarray(action, dtype=np.float32), {
                "model_mode": "split",
                "action_model_ms": latency_ms,
            }

        obs = dict(prefix_payload.obs_context)
        obs["state"] = state

        start = monotonic()
        outputs = self._policy.infer(obs)
        latency_ms = (monotonic() - start) * 1000.0

        actions = np.asarray(outputs["actions"], dtype=np.float32)
        metadata = {
            "model_mode": "fallback_policy_infer",
            "action_model_ms": latency_ms,
        }
        if isinstance(outputs, dict) and "policy_timing" in outputs:
            metadata["policy_timing"] = outputs["policy_timing"]
        return actions, metadata
