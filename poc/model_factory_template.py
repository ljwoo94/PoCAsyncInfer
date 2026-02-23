"""
Template for --model-factory with:
python -m poc.server --backend pi0 --model-factory poc.model_factory_template:create_model

Replace the loading logic with your checkpoint/config path.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


def create_model(**kwargs: Any):
    repo_root = Path(__file__).resolve().parents[1]
    openpi_src = repo_root / "external" / "openpi" / "src"
    if openpi_src.as_posix() not in sys.path:
        sys.path.insert(0, openpi_src.as_posix())

    # TODO: Replace with your actual PI0Pytorch build+load path.
    # Expected return type: openpi.models_pytorch.pi0_pytorch.PI0Pytorch
    raise NotImplementedError(
        "Implement create_model() to return a PI0Pytorch instance. "
        f"Received kwargs={kwargs}"
    )

