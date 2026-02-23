# AsyncInference Implementation Brief

## 1. Goal
- VLM(저주기) + Action Expert(고주기) 비동기 추론 파이프라인 구현
- ROS2 입력, FastAPI 액션 출력, Optional ROS2 액션 publish 지원
- 추후 인터페이스 교체 가능한 Ports & Adapters 구조

## 2. Scope (이번 작업에 포함)
- 포함:
  - 프로젝트 폴더 구조 생성
  - 도메인/포트 인터페이스 정의
  - ROS2 Observation ingress + 4-frame timesync window builder
  - OpenPI observation adapter (`Policy.infer`/`Observation.from_dict` 호환)
  - Feature cache (versioned, single-writer)
  - FastAPI `/v1/action/chunk` 엔드포인트
  - Optional ROS2 action publish fan-out
- 제외:
  - TensorRT 최적화(후속 단계)
  - Redis/외부 캐시(후속 단계, in-memory 먼저)

## 3. Non-Functional Requirements
- 목표 지연:
  - Action API p95: ___ ms 이하
  - VLM encode p95: ___ ms 이하
- 처리율:
  - ROS2 image ingress: 30Hz
  - Action 요청: ___ Hz
- 안정성:
  - stale feature 허용: ___ ms
  - timeout 시 fallback 정책: ___

## 4. OpenPI Input Contract
- 모델: `external/openpi/src/openpi/policies/policy.py`
- 필수 키: `image`, `image_mask`, `state`
- optional 키: `tokenized_prompt`, `tokenized_prompt_mask` (pair), `token_ar_mask`, `token_loss_mask`
- 카메라 키 정책:
  - 기본: `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`
  - 4번째 카메라는 [사용/미사용] 정책 명시

## 5. Interfaces
- Input:
  - ROS2 topics: ___
  - state topic/msg: ___
- Output:
  - FastAPI response schema: ___
  - Optional ROS2 action topic/msg: ___
- Action request payload:
  - fields: state, num_steps, max_feature_age_ms, robot_id, ...
  
## 6. Runtime Architecture
- 프로세스 구성:
  - ingress_ros2 / vlm_worker / action_worker / api_gateway / optional_action_publisher
- 큐/백프레셔 정책:
  - 큐 크기: ___
  - overflow 시: drop-oldest or latest-only
- 캐시 정책:
  - key: robot_id + episode_id + task_id
  - version 증가 규칙
  - TTL

## 7. Deliverables
- 코드 + 실행 방법
- API 명세
- 장애/복구 시나리오
- 테스트:
  - unit: adapter/validation/cache
  - integration: ROS2 ingress -> API action
  
## 8. Acceptance Criteria
- [ ] ROS2 이미지/상태 입력으로 action chunk 생성 가능
- [ ] feature version/age가 응답에 포함
- [ ] optional ROS2 publish on/off 동작
- [ ] 테스트 통과
