from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.domain.entities import CanonicalObservation
from src.domain.errors import ValidationError

OPENPI_REQUIRED_IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


@dataclass(frozen=True)
class OpenPICameraMapping:
    """Maps OpenPI image keys to canonical image keys from ROS ingress."""

    base_0_rgb: str = "base_0_rgb"
    left_wrist_0_rgb: str = "left_wrist_0_rgb"
    right_wrist_0_rgb: str = "right_wrist_0_rgb"

    def as_dict(self) -> dict[str, str]:
        return {
            "base_0_rgb": self.base_0_rgb,
            "left_wrist_0_rgb": self.left_wrist_0_rgb,
            "right_wrist_0_rgb": self.right_wrist_0_rgb,
        }


class OpenPIObservationAdapter:
    """Converts CanonicalObservation into OpenPI Policy.infer input contract."""

    def __init__(self, camera_mapping: OpenPICameraMapping | None = None) -> None:
        self._camera_mapping = camera_mapping or OpenPICameraMapping()

    def to_openpi_dict(self, observation: CanonicalObservation) -> dict[str, Any]:
        images = self._build_images(observation)
        image_mask = self._build_image_masks(observation)
        state = self._validate_state(observation.state)

        payload: dict[str, Any] = {
            "image": images,
            "image_mask": image_mask,
            "state": state,
        }

        self._maybe_add_prompt_fields(payload, observation)
        self._maybe_add_fast_fields(payload, observation)

        self._validate_openpi_payload(payload)
        return payload

    def _build_images(self, observation: CanonicalObservation) -> dict[str, np.ndarray]:
        mapping = self._camera_mapping.as_dict()
        out: dict[str, np.ndarray] = {}
        for openpi_key, canonical_key in mapping.items():
            if canonical_key not in observation.images:
                raise ValidationError(
                    f"Missing image '{canonical_key}' for required OpenPI key '{openpi_key}'"
                )
            image = np.asarray(observation.images[canonical_key])
            out[openpi_key] = self._validate_image(image, openpi_key)
        return out

    def _build_image_masks(self, observation: CanonicalObservation) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        mapping = self._camera_mapping.as_dict()
        for openpi_key, canonical_key in mapping.items():
            raw_mask = observation.image_masks.get(canonical_key, True)
            mask = np.asarray(raw_mask)
            if mask.ndim > 1:
                raise ValidationError(
                    f"Image mask for '{openpi_key}' must be scalar/bool-like. Got shape={mask.shape}"
                )
            out[openpi_key] = mask.astype(np.bool_).reshape(())
        return out

    def _validate_state(self, state: np.ndarray) -> np.ndarray:
        arr = np.asarray(state)
        if arr.ndim != 1:
            raise ValidationError(f"state must be rank-1 float32 array. Got shape={arr.shape}")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        return arr

    def _maybe_add_prompt_fields(self, payload: dict[str, Any], observation: CanonicalObservation) -> None:
        tokens = observation.tokenized_prompt
        mask = observation.tokenized_prompt_mask
        if (tokens is None) != (mask is None):
            raise ValidationError("tokenized_prompt and tokenized_prompt_mask must be provided together")
        if tokens is None:
            return

        token_arr = np.asarray(tokens)
        mask_arr = np.asarray(mask)
        if token_arr.ndim != 1:
            raise ValidationError(f"tokenized_prompt must be rank-1. Got shape={token_arr.shape}")
        if mask_arr.ndim != 1:
            raise ValidationError(f"tokenized_prompt_mask must be rank-1. Got shape={mask_arr.shape}")
        if token_arr.shape[0] != mask_arr.shape[0]:
            raise ValidationError("tokenized_prompt and tokenized_prompt_mask must have same length")

        payload["tokenized_prompt"] = token_arr.astype(np.int32)
        payload["tokenized_prompt_mask"] = mask_arr.astype(np.bool_)

    def _maybe_add_fast_fields(self, payload: dict[str, Any], observation: CanonicalObservation) -> None:
        if observation.token_ar_mask is not None:
            token_ar = np.asarray(observation.token_ar_mask)
            if token_ar.ndim != 1:
                raise ValidationError(f"token_ar_mask must be rank-1. Got shape={token_ar.shape}")
            payload["token_ar_mask"] = token_ar.astype(np.int32)

        if observation.token_loss_mask is not None:
            token_loss = np.asarray(observation.token_loss_mask)
            if token_loss.ndim != 1:
                raise ValidationError(f"token_loss_mask must be rank-1. Got shape={token_loss.shape}")
            payload["token_loss_mask"] = token_loss.astype(np.bool_)

    def _validate_image(self, image: np.ndarray, key: str) -> np.ndarray:
        if image.ndim != 3:
            raise ValidationError(f"image[{key}] must be HWC rank-3. Got shape={image.shape}")
        if image.shape[-1] != 3:
            raise ValidationError(f"image[{key}] channel must be 3. Got shape={image.shape}")
        if image.dtype not in (np.uint8, np.float32):
            raise ValidationError(
                f"image[{key}] dtype must be uint8 or float32 for OpenPI. Got dtype={image.dtype}"
            )
        return image

    def _validate_openpi_payload(self, payload: dict[str, Any]) -> None:
        for key in ("image", "image_mask", "state"):
            if key not in payload:
                raise ValidationError(f"Missing required OpenPI field: {key}")

        images = payload["image"]
        if set(images.keys()) != set(OPENPI_REQUIRED_IMAGE_KEYS):
            raise ValidationError(
                f"OpenPI image keys mismatch. required={OPENPI_REQUIRED_IMAGE_KEYS} got={tuple(images.keys())}"
            )
