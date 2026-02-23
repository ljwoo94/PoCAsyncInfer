from __future__ import annotations

import argparse
import collections
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import time
from typing import Any, Deque

import numpy as np
import requests

try:
    import json_numpy
except Exception:  # pragma: no cover - optional dependency
    json_numpy = None


def _load_xvla_libero_module():
    here = Path(__file__).resolve().parents[1]
    module_path = here / "external" / "X-VLA" / "evaluation" / "libero" / "libero_client.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Cannot find LIBERO evaluator at: {module_path}")
    spec = importlib.util.spec_from_file_location("xvla_libero_client", module_path.as_posix())
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec for: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _flip_agentview(img: np.ndarray) -> np.ndarray:
    return np.flip(np.flip(img, 0), 1)


def _encode_array(arr: np.ndarray) -> Any:
    if json_numpy is not None:
        return json_numpy.dumps(arr)
    return arr.tolist()


class AsyncPrefetchClient:
    """
    LIBERO-compatible policy client with asynchronous chunk prefetch.

    Interface intentionally matches X-VLA's ClientModel:
    - reset()
    - step(obs, goal)
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        session_id: str = "libero",
        timeout_s: float = 60.0,
        prefetch_threshold: int = 3,
        steps: int = 10,
    ):
        self.url = f"http://{host}:{port}/act"
        self.session_id = session_id
        self.timeout_s = timeout_s
        self.prefetch_threshold = prefetch_threshold
        self.steps = steps

        self._module = _load_xvla_libero_module()
        self.processor = self._module.LiberoAbsActionProcessor()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="libero-http")
        self.reset()

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)

    def reset(self) -> None:
        self.action_plan: Deque[list[float]] = collections.deque()
        self.proprio: np.ndarray | None = None
        self._inflight: Future | None = None
        self._request_index = 0

    def _format_query(self, obs: dict, goal: str) -> dict[str, Any]:
        main_view = _flip_agentview(obs["agentview_image"])
        wrist_view = obs["robot0_eye_in_hand_image"]

        closed_loop_proprio = np.concatenate([obs["robo_pos"], obs["robo_ori"], np.array([0.0])], axis=-1)
        closed_loop_proprio = np.concatenate([closed_loop_proprio, np.zeros_like(closed_loop_proprio)], axis=-1)
        if self.proprio is None:
            self.proprio = closed_loop_proprio.astype(np.float32)

        payload = {
            "session_id": self.session_id,
            "request_id": f"{self.session_id}-{self._request_index}",
            "proprio": _encode_array(self.proprio),
            "language_instruction": goal,
            "image0": _encode_array(main_view),
            "image1": _encode_array(wrist_view),
            "domain_id": 3,
            "steps": self.steps,
        }
        self._request_index += 1
        return payload

    def _post_chunk(self, payload: dict[str, Any]) -> np.ndarray:
        response = requests.post(self.url, json=payload, timeout=self.timeout_s)
        response.raise_for_status()
        body = response.json()
        action = np.asarray(body["action"], dtype=np.float32)
        if action.ndim != 2:
            raise RuntimeError(f"Unexpected action shape from server: {action.shape}")
        return action

    def _submit_prefetch(self, payload: dict[str, Any]) -> None:
        if self._inflight is None:
            self._inflight = self.executor.submit(self._post_chunk, payload)

    def _pull_prefetch_result(self) -> np.ndarray:
        if self._inflight is None:
            raise RuntimeError("No inflight request to pull.")
        try:
            return self._inflight.result(timeout=self.timeout_s + 5.0)
        finally:
            self._inflight = None

    def _enqueue_final_actions(self, chunk: np.ndarray) -> None:
        if chunk.shape[1] >= 10:
            target_eef = chunk[:, :3]
            target_axis = self.processor.Rotate6D_to_AxisAngle(chunk[:, 3:9])
            target_grip = chunk[:, 9:10]
            final_action = np.concatenate([target_eef, target_axis, target_grip], axis=-1)
        elif chunk.shape[1] == 7:
            final_action = chunk
        else:
            raise RuntimeError(f"Unsupported action dim for LIBERO control: {chunk.shape}")

        if self.proprio is not None and chunk.shape[1] >= 9:
            self.proprio[:9] = chunk[-1, :9].copy()

        for row in final_action.tolist():
            self.action_plan.append(row)

    def _maybe_prefetch(self, obs: dict, goal: str) -> None:
        if self._inflight is not None:
            return
        if len(self.action_plan) <= self.prefetch_threshold:
            self._submit_prefetch(self._format_query(obs, goal))

    def step(self, obs: dict, goal: str) -> np.ndarray:
        # While consuming current chunk, ask for next chunk early.
        self._maybe_prefetch(obs, goal)

        if not self.action_plan:
            if self._inflight is not None:
                chunk = self._pull_prefetch_result()
            else:
                chunk = self._post_chunk(self._format_query(obs, goal))
            self._enqueue_final_actions(chunk)
            self._maybe_prefetch(obs, goal)

        action_predict = np.asarray(self.action_plan.popleft(), dtype=np.float32)
        action_predict[-1] = 1.0 if action_predict[-1] > 0.5 else -1.0
        return action_predict


def _resolve_server_from_args(args: argparse.Namespace) -> tuple[str, int]:
    if args.connection_info:
        info_path = Path(args.connection_info)
        while not info_path.exists():
            time.sleep(0.5)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        return str(info["host"]), int(info["port"])

    if not args.server_ip or args.server_port is None:
        raise ValueError("Specify either --connection_info or both --server_ip and --server_port.")
    return str(args.server_ip), int(args.server_port)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Async LIBERO Evaluation Client")
    parser.add_argument("--connection_info", type=str, default=None)
    parser.add_argument("--server_ip", type=str, default=None)
    parser.add_argument("--server_port", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="logs")
    parser.add_argument(
        "--task_suites",
        nargs="+",
        default=["libero_10", "libero_spatial", "libero_goal", "libero_object"],
    )
    parser.add_argument("--eval_time", type=int, default=5)
    parser.add_argument("--init_seed", type=int, default=42)
    parser.add_argument("--act_type", type=str, default="abs", choices=["abs", "rel"])
    parser.add_argument("--session_id", type=str, default="libero")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--prefetch_threshold", type=int, default=3)
    parser.add_argument("--timeout_s", type=float, default=60.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    host, port = _resolve_server_from_args(args)

    module = _load_xvla_libero_module()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = AsyncPrefetchClient(
        host=host,
        port=port,
        session_id=args.session_id,
        steps=args.steps,
        prefetch_threshold=args.prefetch_threshold,
        timeout_s=args.timeout_s,
    )
    try:
        results = module.eval_libero(
            agent=client,
            save_path=out_dir,
            num_episodes=args.eval_time,
            init_seed=args.init_seed,
            act_type=args.act_type,
            task_suites=args.task_suites,
        )
    finally:
        client.close()

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

