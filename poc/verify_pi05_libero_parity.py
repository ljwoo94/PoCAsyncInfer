from __future__ import annotations

import argparse
from pathlib import Path
import traceback

import numpy as np

from poc.backends import PI0PolicySplitBackend, load_pi05_libero_policy, parse_act_request
from poc.schemas import ActRequest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Verify parity: Policy.infer vs split PI0 backend (pi05_libero)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--checkpoint-dir", type=str, default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--config-name", type=str, default="pi05_libero")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--num-trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    try:
        policy = load_pi05_libero_policy(
            repo_root=repo_root,
            checkpoint_dir=args.checkpoint_dir,
            config_name=args.config_name,
            pytorch_device=args.device,
            sample_kwargs={"num_steps": args.num_steps},
        )
        backend = PI0PolicySplitBackend(policy=policy, device=args.device)

        from openpi.policies import libero_policy as _libero_policy
    except Exception as exc:
        print("Failed to initialize policy/backend for parity check.")
        print(f"Error: {type(exc).__name__}: {exc}")
        print("Hint: install dependencies and make sure transformers 4.53.2 is available.")
        print(traceback.format_exc())
        return 2

    rng = np.random.default_rng(args.seed)
    action_horizon = int(backend.model.config.action_horizon)
    action_dim = int(backend.model.config.action_dim)

    all_ok = True
    for trial in range(args.num_trials):
        raw = _libero_policy.make_libero_example()
        raw["prompt"] = f"trial-{trial}: move the object to target"

        noise = rng.standard_normal((action_horizon, action_dim)).astype(np.float32)
        ref = policy.infer(raw, noise=noise)

        req = ActRequest(
            session_id="parity",
            request_id=f"trial-{trial}",
            proprio=raw["observation/state"].astype(np.float32),
            language_instruction=str(raw["prompt"]),
            image0=raw["observation/image"],
            image1=raw["observation/wrist_image"],
            steps=args.num_steps,
        )
        parsed = parse_act_request(req, state_dim=backend.state_dim, max_token_len=backend.max_token_len)
        context = backend.run_vlm_stage(parsed)
        split_actions = backend.run_expert_stage(context, steps=args.num_steps, noise=noise)

        ref_actions = np.asarray(ref["actions"], dtype=np.float32)
        if ref_actions.shape != split_actions.shape:
            print(f"[trial {trial}] shape mismatch: ref={ref_actions.shape}, split={split_actions.shape}")
            all_ok = False
            continue

        diff = np.abs(ref_actions - split_actions)
        max_abs = float(diff.max())
        mean_abs = float(diff.mean())
        ok = bool(np.allclose(ref_actions, split_actions, atol=args.atol, rtol=args.rtol))
        print(f"[trial {trial}] allclose={ok} max_abs={max_abs:.6e} mean_abs={mean_abs:.6e}")
        all_ok = all_ok and ok

    if all_ok:
        print("PARITY_CHECK: PASS")
        return 0
    print("PARITY_CHECK: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

