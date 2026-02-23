from __future__ import annotations

from dataclasses import dataclass, field
import os


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RuntimeSettings:
    # Runtime mode
    robot_id: str = field(default_factory=lambda: os.getenv("ASYNC_ROBOT_ID", "robot-1"))

    # Queue and timing
    observation_queue_size: int = field(default_factory=lambda: int(os.getenv("OBS_QUEUE_SIZE", "4")))
    action_queue_size: int = field(default_factory=lambda: int(os.getenv("ACTION_QUEUE_SIZE", "64")))
    timesync_max_skew_ms: int = field(default_factory=lambda: int(os.getenv("TIMESYNC_MAX_SKEW_MS", "35")))

    # Feature freshness
    default_max_feature_age_ms: int = field(default_factory=lambda: int(os.getenv("MAX_FEATURE_AGE_MS", "250")))

    # API
    host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8010")))

    # Optional output fan-out
    enable_ros2_action_publish: bool = field(
        default_factory=lambda: _env_bool("ENABLE_ROS2_ACTION_PUBLISH", False)
    )
    ros2_action_topic: str = field(default_factory=lambda: os.getenv("ROS2_ACTION_TOPIC", "/action_chunk"))

    # OpenPI image mapping
    base_cam_key: str = field(default_factory=lambda: os.getenv("OPENPI_BASE_CAM", "base_0_rgb"))
    left_wrist_cam_key: str = field(default_factory=lambda: os.getenv("OPENPI_LEFT_WRIST_CAM", "left_wrist_0_rgb"))
    right_wrist_cam_key: str = field(default_factory=lambda: os.getenv("OPENPI_RIGHT_WRIST_CAM", "right_wrist_0_rgb"))

    # Ingress required camera keys (4-camera timesync)
    ingress_camera_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            os.getenv(
                "INGRESS_CAMERA_KEYS",
                "base_0_rgb,left_wrist_0_rgb,right_wrist_0_rgb,top_0_rgb",
            ).split(",")
        )
    )
