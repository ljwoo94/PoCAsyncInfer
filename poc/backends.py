from __future__ import annotations

import contextlib
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
from typing import Any, Protocol

import numpy as np
import torch

from poc.schemas import ActRequest

try:
    import json_numpy
except Exception:  # pragma: no cover - optional dependency
    json_numpy = None


def _decode_array(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    if isinstance(value, str):
        if json_numpy is not None:
            try:
                return np.asarray(json_numpy.loads(value))
            except Exception:
                pass
        return np.asarray(json.loads(value))
    raise TypeError(f"Unsupported array payload type: {type(value)!r}")


def _ensure_hwc3(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3:
        raise ValueError(f"Expected image shape (H,W,C), got {image.shape}")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel image, got {image.shape}")
    return image


def _to_uint8_image(image: np.ndarray) -> np.ndarray:
    image = _ensure_hwc3(np.asarray(image))
    if np.issubdtype(image.dtype, np.floating):
        if image.max() <= 1.5 and image.min() >= -1.5:
            image = (np.clip(image, -1.0, 1.0) + 1.0) * 127.5
        image = np.clip(image, 0.0, 255.0)
        return image.astype(np.uint8)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _normalize_image(image: np.ndarray) -> np.ndarray:
    image = _ensure_hwc3(image).astype(np.float32)
    if image.max() > 1.5:
        image = image / 255.0 * 2.0 - 1.0
    else:
        image = np.clip(image, -1.0, 1.0)
    return image


def _pseudo_tokenize(text: str, max_token_len: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)[:max_token_len]
    tokens = np.zeros((max_token_len,), dtype=np.int64)
    mask = np.zeros((max_token_len,), dtype=np.bool_)
    if data.size:
        tokens[: data.size] = data.astype(np.int64) + 1
        mask[: data.size] = True
    return tokens[None, :], mask[None, :]


def _pad_or_trim_state(proprio: np.ndarray, state_dim: int) -> np.ndarray:
    flat = proprio.astype(np.float32).reshape(-1)
    if flat.size >= state_dim:
        out = flat[:state_dim]
    else:
        out = np.zeros((state_dim,), dtype=np.float32)
        out[: flat.size] = flat
    return out[None, :]


@dataclass
class ParsedObservation:
    # normalized images/tokens for mock backend path
    image0: np.ndarray
    image1: np.ndarray
    state: np.ndarray
    tokenized_prompt: np.ndarray
    tokenized_prompt_mask: np.ndarray

    # raw values for official openpi transform path
    image0_raw_uint8: np.ndarray
    image1_raw_uint8: np.ndarray
    proprio_raw: np.ndarray
    language_instruction: str


def parse_act_request(
    req: ActRequest,
    *,
    state_dim: int,
    max_token_len: int,
) -> ParsedObservation:
    raw0 = _to_uint8_image(_decode_array(req.image0))
    raw1 = raw0 if req.image1 is None else _to_uint8_image(_decode_array(req.image1))
    proprio = _decode_array(req.proprio).astype(np.float32).reshape(-1)
    tokens, token_mask = _pseudo_tokenize(req.language_instruction, max_token_len=max_token_len)
    state = _pad_or_trim_state(proprio, state_dim=state_dim)
    return ParsedObservation(
        image0=_normalize_image(raw0),
        image1=_normalize_image(raw1),
        state=state,
        tokenized_prompt=tokens,
        tokenized_prompt_mask=token_mask,
        image0_raw_uint8=raw0,
        image1_raw_uint8=raw1,
        proprio_raw=proprio,
        language_instruction=req.language_instruction,
    )


@dataclass
class PI0PrefixContext:
    state: torch.Tensor
    prefix_pad_masks: torch.Tensor
    past_key_values: Any
    # optional, used by policy-transform backend
    inputs_dict: dict[str, torch.Tensor] | None = None


class AsyncInferenceBackend(Protocol):
    device: str
    state_dim: int
    max_token_len: int

    def run_vlm_stage(self, obs: ParsedObservation, stream: torch.cuda.Stream | None = None) -> Any: ...

    def run_expert_stage(
        self,
        context: Any,
        *,
        steps: int,
        stream: torch.cuda.Stream | None = None,
        noise: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray: ...


@contextlib.contextmanager
def _maybe_cuda_stream(stream: torch.cuda.Stream | None, device: str):
    if stream is not None and torch.cuda.is_available() and device.startswith("cuda"):
        with torch.cuda.stream(stream):
            yield
        return
    yield


class MockPI0Backend:
    """PoC backend that mimics PI0 two-stage inference without model weights."""

    def __init__(
        self,
        *,
        device: str = "cuda:0",
        action_horizon: int = 16,
        action_dim: int = 10,
        hidden_dim: int = 256,
        state_dim: int = 32,
        max_token_len: int = 64,
        seed: int = 0,
    ):
        self.device = device
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.max_token_len = max_token_len

        gen_device = self.device if self.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        g = torch.Generator(device=gen_device)
        g.manual_seed(seed)

        self.w_img = torch.randn((3, hidden_dim), generator=g, device=gen_device, dtype=torch.float32) * 0.03
        self.w_state = torch.randn((state_dim, hidden_dim), generator=g, device=gen_device, dtype=torch.float32) * 0.03
        self.w_text = torch.randn((1, hidden_dim), generator=g, device=gen_device, dtype=torch.float32) * 0.03
        self.w_denoise = torch.randn((hidden_dim, hidden_dim), generator=g, device=gen_device, dtype=torch.float32) * 0.02
        self.w_out = torch.randn((hidden_dim, action_dim), generator=g, device=gen_device, dtype=torch.float32) * 0.02

    def run_vlm_stage(self, obs: ParsedObservation, stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        with torch.inference_mode(), _maybe_cuda_stream(stream, self.device):
            dev = self.w_img.device
            img0 = torch.from_numpy(obs.image0).to(dev, dtype=torch.float32)
            img1 = torch.from_numpy(obs.image1).to(dev, dtype=torch.float32)
            state = torch.from_numpy(obs.state).to(dev, dtype=torch.float32)
            tok = torch.from_numpy(obs.tokenized_prompt.astype(np.float32)).to(dev)

            img_feat = torch.cat([img0.reshape(-1, 3), img1.reshape(-1, 3)], dim=0).mean(dim=0, keepdim=True)
            txt_feat = tok.mean(dim=1, keepdim=True)

            context = torch.tanh(img_feat @ self.w_img + state @ self.w_state + txt_feat @ self.w_text)
            return context.squeeze(0)

    def run_expert_stage(
        self,
        context: torch.Tensor,
        *,
        steps: int,
        stream: torch.cuda.Stream | None = None,
        noise: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        denoise_steps = max(int(steps), 1)
        with torch.inference_mode(), _maybe_cuda_stream(stream, self.device):
            dev = self.w_out.device
            if noise is None:
                x_t = torch.randn((self.action_horizon, self.hidden_dim), device=dev, dtype=torch.float32)
            else:
                if isinstance(noise, np.ndarray):
                    x_t = torch.from_numpy(noise).to(dev, dtype=torch.float32)
                else:
                    x_t = noise.to(dev, dtype=torch.float32)
                if x_t.ndim == 3:
                    x_t = x_t[0]
                if x_t.shape != (self.action_horizon, self.hidden_dim):
                    raise ValueError(f"Expected noise shape {(self.action_horizon, self.hidden_dim)}, got {tuple(x_t.shape)}")
            dt = -1.0 / float(denoise_steps)
            for _ in range(denoise_steps):
                v_t = torch.tanh(x_t @ self.w_denoise + context[None, :])
                x_t = x_t + dt * v_t
            actions = torch.tanh(x_t @ self.w_out)
            return actions.detach().cpu().numpy().astype(np.float32)


class _SimpleObservation:
    def __init__(
        self,
        *,
        images: dict[str, torch.Tensor],
        image_masks: dict[str, torch.Tensor],
        state: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
    ):
        self.images = images
        self.image_masks = image_masks
        self.state = state
        self.tokenized_prompt = tokenized_prompt
        self.tokenized_prompt_mask = tokenized_prompt_mask
        self.token_ar_mask = None
        self.token_loss_mask = None


class PI0SplitBackend:
    """
    Splits PI0Pytorch inference into:
    1) VLM prefix embed + KV-cache
    2) Action expert denoising
    """

    def __init__(
        self,
        model: Any,
        *,
        device: str = "cuda:0",
        output_action_dim: int = 10,
        state_dim: int = 32,
        max_token_len: int | None = None,
    ):
        self.model = model
        self.device = device
        self.output_action_dim = output_action_dim
        self.state_dim = state_dim
        self.max_token_len = max_token_len or int(getattr(model.config, "max_token_len", 64))
        self.model.eval()
        self.model.to(self.device)

        # Local import so server can run with mock backend even without openpi.
        from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # pylint: disable=import-error

        self._make_att_2d_masks = make_att_2d_masks

    def _to_model_observation(self, obs: ParsedObservation) -> _SimpleObservation:
        dev = torch.device(self.device)
        image0 = torch.from_numpy(obs.image0).to(dev, dtype=torch.float32)[None, ...]
        image1 = torch.from_numpy(obs.image1).to(dev, dtype=torch.float32)[None, ...]
        state = torch.from_numpy(obs.state).to(dev, dtype=torch.float32)
        tokens = torch.from_numpy(obs.tokenized_prompt).to(dev, dtype=torch.int64)
        token_mask = torch.from_numpy(obs.tokenized_prompt_mask).to(dev, dtype=torch.bool)
        image_mask = torch.ones((1,), dtype=torch.bool, device=dev)

        images = {
            "base_0_rgb": image0,
            "left_wrist_0_rgb": image1,
            "right_wrist_0_rgb": image1,
        }
        masks = {key: image_mask for key in images}
        return _SimpleObservation(
            images=images,
            image_masks=masks,
            state=state,
            tokenized_prompt=tokens,
            tokenized_prompt_mask=token_mask,
        )

    def run_vlm_stage_from_model_observation(
        self, model_obs: Any, stream: torch.cuda.Stream | None = None
    ) -> PI0PrefixContext:
        with torch.inference_mode(), _maybe_cuda_stream(stream, self.device):
            images, img_masks, lang_tokens, lang_masks, state = self.model._preprocess_observation(  # noqa: SLF001
                model_obs, train=False
            )

            prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
            )
            prefix_att_2d_masks = self._make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = self.model._prepare_attention_masks_4d(prefix_att_2d_masks)  # noqa: SLF001

            self.model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
            _, past_key_values = self.model.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
            return PI0PrefixContext(
                state=state,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
            )

    def run_vlm_stage(self, obs: ParsedObservation, stream: torch.cuda.Stream | None = None) -> PI0PrefixContext:
        torch_obs = self._to_model_observation(obs)
        return self.run_vlm_stage_from_model_observation(torch_obs, stream=stream)

    def run_expert_stage(
        self,
        context: PI0PrefixContext,
        *,
        steps: int,
        stream: torch.cuda.Stream | None = None,
        noise: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        denoise_steps = max(int(steps), 1)
        with torch.inference_mode(), _maybe_cuda_stream(stream, self.device):
            bsize = context.state.shape[0]
            action_horizon = int(self.model.config.action_horizon)
            action_dim = int(self.model.config.action_dim)
            dev = torch.device(self.device)

            if noise is None:
                x_t = self.model.sample_noise((bsize, action_horizon, action_dim), dev)
            else:
                if isinstance(noise, np.ndarray):
                    x_t = torch.from_numpy(noise).to(dev, dtype=torch.float32)
                else:
                    x_t = noise.to(dev, dtype=torch.float32)
                if x_t.ndim == 2:
                    x_t = x_t[None, ...]
                if tuple(x_t.shape) != (bsize, action_horizon, action_dim):
                    raise ValueError(
                        f"Expected noise shape {(bsize, action_horizon, action_dim)}, got {tuple(x_t.shape)}"
                    )

            dt = torch.tensor(-1.0 / float(denoise_steps), dtype=torch.float32, device=dev)
            for step_idx in range(denoise_steps):
                current_time = torch.full((bsize,), 1.0 + float(dt) * step_idx, dtype=torch.float32, device=dev)
                v_t = self.model.denoise_step(
                    context.state,
                    context.prefix_pad_masks,
                    context.past_key_values,
                    x_t,
                    current_time,
                )
                x_t = x_t + dt * v_t

            actions = x_t[:, :, : self.output_action_dim]
            return actions[0].detach().cpu().float().numpy()


class PI0PolicySplitBackend(PI0SplitBackend):
    """
    PI0 split backend that uses official openpi policy input/output transforms.
    This backend is used for real `pi05_libero` parity checks.
    """

    def __init__(self, policy: Any, *, device: str = "cuda:0", output_action_dim: int | None = None):
        self.policy = policy
        model = policy._model  # noqa: SLF001
        out_dim = output_action_dim or int(model.config.action_dim)
        super().__init__(
            model,
            device=device,
            output_action_dim=out_dim,
            state_dim=int(model.config.action_dim),
            max_token_len=int(model.config.max_token_len),
        )
        self._input_transform = policy._input_transform  # noqa: SLF001
        self._output_transform = policy._output_transform  # noqa: SLF001
        self._sample_kwargs = dict(policy._sample_kwargs)  # noqa: SLF001

    def _build_raw_policy_obs(self, obs: ParsedObservation) -> dict[str, Any]:
        return {
            "observation/image": obs.image0_raw_uint8,
            "observation/wrist_image": obs.image1_raw_uint8,
            "observation/state": obs.proprio_raw.astype(np.float32),
            "prompt": obs.language_instruction,
        }

    def _to_policy_model_inputs(self, raw_obs: dict[str, Any]) -> dict[str, torch.Tensor]:
        import jax

        inputs = jax.tree.map(lambda x: x, raw_obs)
        inputs = self._input_transform(inputs)
        return jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self.device)[None, ...], inputs)

    def run_vlm_stage(self, obs: ParsedObservation, stream: torch.cuda.Stream | None = None) -> PI0PrefixContext:
        inputs = self._to_policy_model_inputs(self._build_raw_policy_obs(obs))
        from openpi.models import model as _model

        model_obs = _model.Observation.from_dict(inputs)
        context = self.run_vlm_stage_from_model_observation(model_obs, stream=stream)
        context.inputs_dict = inputs
        return context

    def run_expert_stage(
        self,
        context: PI0PrefixContext,
        *,
        steps: int,
        stream: torch.cuda.Stream | None = None,
        noise: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray:
        steps_eff = int(steps if steps > 0 else self._sample_kwargs.get("num_steps", 10))
        raw_actions = super().run_expert_stage(context, steps=steps_eff, stream=stream, noise=noise)
        if context.inputs_dict is None:
            return raw_actions

        outputs = {
            "state": np.asarray(context.inputs_dict["state"][0].detach().cpu()),
            "actions": np.asarray(raw_actions),
        }
        outputs = self._output_transform(outputs)
        return np.asarray(outputs["actions"], dtype=np.float32)


def ensure_openpi_runtime(
    repo_root: Path,
    *,
    install_transformers_replace: bool = True,
) -> None:
    openpi_src = repo_root / "external" / "openpi" / "src"
    openpi_client_src = repo_root / "external" / "openpi" / "packages" / "openpi-client" / "src"
    for src in (openpi_src, openpi_client_src):
        if src.exists() and src.as_posix() not in sys.path:
            sys.path.insert(0, src.as_posix())

    if not install_transformers_replace:
        return

    import transformers

    src_root = openpi_src / "openpi" / "models_pytorch" / "transformers_replace"
    dst_root = Path(transformers.__file__).resolve().parent
    if not src_root.exists():
        return

    for child in src_root.iterdir():
        dst = dst_root / child.name
        if child.is_dir():
            shutil.copytree(child, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(child, dst)


def load_pi05_libero_policy(
    *,
    repo_root: Path,
    checkpoint_dir: str = "gs://openpi-assets/checkpoints/pi05_libero",
    config_name: str = "pi05_libero",
    pytorch_device: str = "cuda:0",
    sample_kwargs: dict[str, Any] | None = None,
) -> Any:
    ensure_openpi_runtime(repo_root, install_transformers_replace=True)
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    return _policy_config.create_trained_policy(
        _config.get_config(config_name),
        checkpoint_dir,
        pytorch_device=pytorch_device,
        sample_kwargs=sample_kwargs,
    )


def load_object(spec: str) -> Any:
    module_name, attr_path = spec.split(":", 1)
    module = importlib.import_module(module_name)
    target = module
    for attr in attr_path.split("."):
        target = getattr(target, attr)
    return target


def load_model_from_factory(factory_spec: str, kwargs: dict[str, Any]) -> Any:
    factory = load_object(factory_spec)
    if not callable(factory):
        raise TypeError(f"Model factory is not callable: {factory_spec}")
    return factory(**kwargs)

