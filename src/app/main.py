from __future__ import annotations

import logging

import uvicorn

from src.app.settings import RuntimeSettings
from src.app.wiring import build_runtime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

_runtime = build_runtime(settings=RuntimeSettings())
app = _runtime.app


def main() -> None:
    settings = _runtime.settings
    uvicorn.run("src.app.main:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    main()
