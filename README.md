# Async Inference PoC

Minimal async runtime PoC for:
- ROS2 ingress (30Hz image/state)
- low-frequency VLM prefix update
- high-frequency action inference API (FastAPI)
- optional action fan-out publisher

## Why this PoC structure
This PoC intentionally keeps the runtime path short:
- `src/app/wiring.py`: all dependency wiring
- `src/runtime/workers/vlm_loop.py`: async prefix update worker
- `src/runtime/workers/action_loop.py`: action worker + queue
- `src/adapters/model/openpi/openpi_observation_adapter.py`: strict OpenPI input validation
- `src/adapters/input/fastapi/router_action.py`: `/v1/action/chunk`, `/v1/health`, `/v1/metrics`

The additional `ports/` and `contracts` files remain lightweight and can be collapsed further if you want an even flatter PoC.

## Run
```bash
pip install -r requirements-poc.txt
```

Then run:
```bash
python -m src.app.main
```

Default API: `http://0.0.0.0:8010`

## Environment variables
- `ASYNC_ROBOT_ID` (default: `robot-1`)
- `OBS_QUEUE_SIZE` (default: `4`)
- `ACTION_QUEUE_SIZE` (default: `64`)
- `TIMESYNC_MAX_SKEW_MS` (default: `35`)
- `MAX_FEATURE_AGE_MS` (default: `250`)
- `API_HOST` (default: `0.0.0.0`)
- `API_PORT` (default: `8010`)
- `ENABLE_ROS2_ACTION_PUBLISH` (default: `false`)
- `INGRESS_CAMERA_KEYS` (default: `base_0_rgb,left_wrist_0_rgb,right_wrist_0_rgb,top_0_rgb`)

## Tests
```bash
pytest -q
```

## Notes on OpenPI compatibility
`OpenPIObservationAdapter` enforces `Policy.infer -> Observation.from_dict` contract:
- required keys: `image`, `image_mask`, `state`
- optional pairs: `tokenized_prompt` + `tokenized_prompt_mask`
- image dtype: `uint8` or `float32`
- state dtype: `float32`
