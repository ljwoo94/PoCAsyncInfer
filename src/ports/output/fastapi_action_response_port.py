from __future__ import annotations

from typing import Protocol

from src.domain.entities import ActionChunk


class FastAPIActionResponsePort(Protocol):
    def to_response(self, chunk: ActionChunk) -> dict: ...
