from __future__ import annotations

from typing import Any, Protocol


class VLMEncoderPort(Protocol):
    def encode_prefix(self, openpi_observation: dict[str, Any]) -> Any: ...
