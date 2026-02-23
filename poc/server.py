from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
import uvicorn

from poc.async_engine import AsyncPI0Engine
from poc.backends import (
    MockPI0Backend,
    PI0PolicySplitBackend,
    PI0SplitBackend,
    ensure_openpi_runtime,
    load_model_from_factory,
    load_pi05_libero_policy,
    parse_act_request,
)
from poc.schemas import ActRequest, ActResponse


def build_backend(args: argparse.Namespace) -> Any:
    if args.backend == "mock":
        return MockPI0Backend(
            device=args.device,
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            max_token_len=args.max_token_len,
            seed=args.seed,
        )

    if args.backend == "pi05_libero":
        repo_root = Path(__file__).resolve().parents[1]
        policy = load_pi05_libero_policy(
            repo_root=repo_root,
            checkpoint_dir=args.checkpoint_dir,
            config_name=args.config_name,
            pytorch_device=args.device,
            sample_kwargs={"num_steps": args.default_num_steps},
        )
        return PI0PolicySplitBackend(policy=policy, device=args.device)

    if args.model_factory is None:
        raise ValueError("--model-factory is required when --backend=pi0")
    kwargs = json.loads(args.factory_kwargs)
    model = load_model_from_factory(args.model_factory, kwargs)
    return PI0SplitBackend(
        model=model,
        device=args.device,
        output_action_dim=args.action_dim,
        state_dim=args.state_dim,
        max_token_len=args.max_token_len,
    )


def create_app(args: argparse.Namespace) -> FastAPI:
    backend = build_backend(args)
    engine = AsyncPI0Engine(backend=backend, max_queue_size=args.max_queue_size)

    app = FastAPI(title="Async PI0 Single-GPU PoC", version="0.1.0")

    @app.on_event("startup")
    def _startup() -> None:
        engine.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:
        engine.stop()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "backend": args.backend, "queue_depth": engine.queue_depth}

    @app.post("/act", response_model=ActResponse)
    async def act(req: ActRequest) -> ActResponse:
        try:
            parsed = parse_act_request(
                req,
                state_dim=backend.state_dim,
                max_token_len=backend.max_token_len,
            )
            future = engine.submit(req, parsed)
            result = await asyncio.wrap_future(future)
            return ActResponse(**result)
        except Exception as exc:  # pragma: no cover - runtime path
            raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async PI0 FastAPI server (single GPU PoC)")
    parser.add_argument("--backend", choices=["mock", "pi0", "pi05_libero"], default="mock")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-queue-size", type=int, default=128)

    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--max-token-len", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--action-dim", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--default-num-steps", type=int, default=10)
    parser.add_argument("--checkpoint-dir", type=str, default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--config-name", type=str, default="pi05_libero")

    parser.add_argument(
        "--model-factory",
        type=str,
        default=None,
        help="Factory path: 'module.submodule:function'. Must return instantiated PI0Pytorch model.",
    )
    parser.add_argument(
        "--factory-kwargs",
        type=str,
        default="{}",
        help="JSON kwargs passed to --model-factory callable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.backend in {"pi0", "pi05_libero"}:
        repo_root = Path(__file__).resolve().parents[1]
        ensure_openpi_runtime(repo_root, install_transformers_replace=True)

    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
