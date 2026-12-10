"""KBC v4 학습용 데이터셋 구축 도구 (plans/auto-cut-plan.md 2단계).

- labels: 기사 경계 정답 로더 (1단계 kbc.boundary-labels/1, 사람 검수본 kbc.human_annotations.v1)
- splits: 방송일 단위 train/val/test 고정 분할과 평가 방송 누수 방지
- evidence: Whisper 전사, 장면 전환, 얼굴 위치, 여성/남성 앵커 근거
- examples: Qwen·Nemotron 공통 chat messages JSONL 변환
- manifest/build: 원본 URL·영상 ID·해시로 고정한 데이터셋 버전
- feedback: 검수 UI 사람 수정 이벤트의 디스크 저장 (append-only)

모델 가중치, 원본 영상, v2/v3 자산은 읽거나 쓰지 않는다.
"""
