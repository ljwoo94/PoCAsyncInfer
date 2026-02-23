import numpy as np
import pytest

from src.adapters.model.openpi.openpi_observation_adapter import OpenPIObservationAdapter
from src.domain.entities import CanonicalObservation
from src.domain.errors import ValidationError


def make_obs() -> CanonicalObservation:
    h, w = 16, 16
    img = np.zeros((h, w, 3), dtype=np.uint8)
    state = np.ones((8,), dtype=np.float32)
    return CanonicalObservation(
        robot_id="r1",
        timestamp_ns=1,
        images={
            "base_0_rgb": img,
            "left_wrist_0_rgb": img,
            "right_wrist_0_rgb": img,
            "top_0_rgb": img,
        },
        image_masks={
            "base_0_rgb": True,
            "left_wrist_0_rgb": True,
            "right_wrist_0_rgb": True,
            "top_0_rgb": True,
        },
        state=state,
    )


def test_openpi_adapter_valid_payload() -> None:
    adapter = OpenPIObservationAdapter()
    payload = adapter.to_openpi_dict(make_obs())

    assert set(payload.keys()) >= {"image", "image_mask", "state"}
    assert payload["state"].dtype == np.float32
    assert set(payload["image"].keys()) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}


def test_openpi_adapter_invalid_image_shape() -> None:
    obs = make_obs()
    obs.images["base_0_rgb"] = np.zeros((16, 16), dtype=np.uint8)

    adapter = OpenPIObservationAdapter()
    with pytest.raises(ValidationError):
        adapter.to_openpi_dict(obs)


def test_openpi_adapter_prompt_pair_validation() -> None:
    obs = make_obs()
    obs.tokenized_prompt = np.ones((4,), dtype=np.int32)
    obs.tokenized_prompt_mask = None

    adapter = OpenPIObservationAdapter()
    with pytest.raises(ValidationError):
        adapter.to_openpi_dict(obs)
