import time

import numpy as np
from fastapi.testclient import TestClient

from src.app.settings import RuntimeSettings
from src.app.wiring import build_runtime


def test_ingress_to_action_api_flow() -> None:
    settings = RuntimeSettings(
        robot_id="robot-1",
        observation_queue_size=2,
        action_queue_size=4,
        timesync_max_skew_ms=100,
        ingress_camera_keys=("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb", "top_0_rgb"),
    )
    container = build_runtime(settings=settings)

    with TestClient(container.app) as client:
        ingress = container.app.state.runtime["ingress_controller"]

        state = np.ones((8,), dtype=np.float32)
        ingress.on_state(state=state, timestamp_ns=1_000_000)

        image = np.zeros((32, 32, 3), dtype=np.uint8)
        ingress.on_image("base_0_rgb", image=image, timestamp_ns=1_000_010)
        ingress.on_image("left_wrist_0_rgb", image=image, timestamp_ns=1_000_020)
        ingress.on_image("right_wrist_0_rgb", image=image, timestamp_ns=1_000_030)
        ingress.on_image("top_0_rgb", image=image, timestamp_ns=1_000_040)

        # Give worker a short moment to update feature cache.
        time.sleep(0.05)

        resp = client.post(
            "/v1/action/chunk",
            json={
                "robot_id": "robot-1",
                "state": state.tolist(),
                "num_steps": 4,
                "max_feature_age_ms": 1000,
                "timeout_ms": 1000,
            },
        )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["robot_id"] == "robot-1"
        assert data["feature_version"] >= 1
        assert isinstance(data["action"], list)
