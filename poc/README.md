# Async PI0 Single-GPU PoC

이 PoC는 `external/openpi/src/openpi/policies/policy.py`의 `infer` 흐름과  
`external/openpi/src/openpi/models_pytorch/pi0_pytorch.py`의 `sample_actions` 구조를 분리해서:

1. `VLM stage` (prefix embed + KV cache)
2. `Action Expert stage` (denoise loop)

를 비동기 파이프라인으로 실행하는 최소 구조입니다.

## 구성

- `poc/server.py`
  - FastAPI `/act` 엔드포인트 제공
  - `deploy.py` 스타일로 action chunk 응답
  - 내부는 2-stage 워커(`poc/async_engine.py`)
- `poc/backends.py`
  - `MockPI0Backend`: 가중치 없이 파이프라인 성능/동작 검증
  - `PI0SplitBackend`: 실제 `PI0Pytorch`를 VLM/Expert로 분리 실행
- `poc/libero_async_client.py`
  - `external/X-VLA/evaluation/libero/libero_client.py` evaluator를 재사용
  - action chunk 소비 중 다음 chunk를 prefetch해서 비동기 중첩 실행

## 설치

```bash
pip install -r poc/requirements.txt
```

## 서버 실행 (Mock)

```bash
python -m poc.server --backend mock --device cuda:0 --port 8010
```

헬스 체크:

```bash
curl http://127.0.0.1:8010/healthz
```

## 서버 실행 (실제 PI0 커스텀)

`PI0SplitBackend`는 모델을 직접 생성해 주는 factory 함수가 필요합니다.

```bash
python -m poc.server ^
  --backend pi0 ^
  --device cuda:0 ^
  --model-factory your_module:create_model ^
  --factory-kwargs "{\"ckpt\":\"...\"}"
```

`your_module:create_model`은 `PI0Pytorch` 인스턴스를 반환해야 합니다.

## 서버 실행 (실제 pi05_libero 체크포인트)

```bash
python -m poc.server ^
  --backend pi05_libero ^
  --device cuda:0 ^
  --checkpoint-dir gs://openpi-assets/checkpoints/pi05_libero ^
  --config-name pi05_libero ^
  --default-num-steps 10 ^
  --port 8010
```

이 모드는 `openpi`의 공식 policy transform 경로를 그대로 사용합니다.

## 실제 동일성 검증 (Policy.infer vs 분할 실행)

```bash
python -m poc.verify_pi05_libero_parity ^
  --device cuda:0 ^
  --checkpoint-dir gs://openpi-assets/checkpoints/pi05_libero ^
  --num-steps 10 ^
  --num-trials 3
```

검증 기준:
- 동일 입력(raw libero-style obs)
- 동일 noise
- `Policy.infer()` 결과와 PoC 분할 실행 결과를 `allclose`로 비교

## Libero 평가 실행

```bash
python -m poc.libero_async_client ^
  --server_ip 127.0.0.1 ^
  --server_port 8010 ^
  --task_suites libero_goal libero_spatial libero_10 ^
  --eval_time 5 ^
  --steps 10 ^
  --prefetch_threshold 3
```

## 비동기 동작 포인트

- 서버:
  - `vlm-worker`와 `expert-worker`를 분리하고, CUDA stream도 분리
  - 요청 `n`의 Expert stage와 요청 `n+1`의 VLM stage를 파이프라인 처리
- 클라이언트:
  - action queue가 일정 길이 이하가 되면 다음 chunk를 미리 요청(prefetch)
  - 환경 rollout과 서버 추론을 중첩

## 참고

- 이 PoC는 구조 검증용입니다. 텍스트 토크나이즈는 간단한 pseudo tokenizer를 사용합니다.
- 단, `--backend pi05_libero`에서는 pseudo tokenizer가 아니라 openpi 공식 transform/tokenizer를 사용합니다.
- 실제 task 성공률을 위해서는 모델 전처리/토크나이저/정규화를 학습 구성과 맞춰야 합니다.
