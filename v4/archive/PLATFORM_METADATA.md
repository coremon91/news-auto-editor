# KBC v4 플랫폼 메타데이터 경계

## 현재 구현됨

`build_catalog.py`는 `runs/baseline_20261103/assets/{asset_id}`의 JSON 메타데이터만 읽어 `v4/catalog.sqlite`에 목록화한다. 원본 WebM, WAV, 프레임 이미지, 모델 가중치 및 v2/v3 파일을 수정하거나 읽지 않는다. 네트워크, 모델 로딩, 추론 및 학습도 수행하지 않는다.

카탈로그의 기준 엔터티는 안정적인 `asset_id`와 원본 `source_sha256`이다. 같은 `asset_id`에 다른 SHA가 들어오거나, 같은 SHA가 다른 asset에 연결되면 빌더는 중단한다. 이는 원본 자산을 교체하거나 카탈로그에서 다른 방송으로 바꾸지 않기 위한 일관성 가드다.

저장 항목은 다음과 같다.

- 원본 자산: 경로, SHA-256, 방송일, dev/eval split, 길이, 원본 프레임 기준 시간축
- 파생물: asset/audio alignment/frames index/STT JSON의 경로, 파일 SHA, lineage, 모델 revision 및 검수 상태
- 프레임: 실제 원본 프레임의 `time_sec`, 원본 frame index, nominal sampling time
- STT: 원시 구간의 시간, 텍스트, 단어 수와 신뢰도 관련 수치
- 분석 결과 참조: A/B/C prediction JSON의 경로와 provenance 요약
- 인간 정답 참조: gold JSON의 경로와 선언된 검수 메타데이터. 이 항목은 항상 `reference_only_not_autoapproved`이며 카탈로그가 정답을 승인하지 않는다.

STT가 진행 중이면 `stt.json`이 없는 것이 정상이다. 그 경우 자산/프레임/정렬 정보만 upsert하며, STT 완료 후 같은 명령을 다시 실행하면 STT 행을 추가 또는 갱신한다.

## 시간축과 데이터 분리

모든 시간은 `asset.json`의 `time_axis`, 즉 **첫 디코드 원본 비디오 프레임을 0초로 하는 초 단위**를 따른다. 프레임 timestamp는 균일 샘플링 가정이 아니라 원본 프레임 PTS에서 유래한다. 오디오 정렬과 STT timestamp도 이 기준에 맞춘 파생물로 기록한다.

카탈로그는 데이터/메타데이터 저장소이지 모델 저장소가 아니다. 모델 경로, 가중치, adapter, optimizer, checkpoint는 포함하지 않는다. prediction은 모델 입력이나 정답이 아니라 분석 결과의 참조일 뿐이다.

`review_status: unreviewed` 또는 provisional prediction은 인간 정답이 아니다. reviewed gold는 인간 검수자, 검수 시각 및 원본 영상·음성 source가 있어야 평가 도구의 human-gold gate를 통과한다. 카탈로그는 그 JSON을 읽더라도 검수의 사실성이나 정확도를 자동으로 보증하지 않는다.

## 향후 계획이며 현재 미구현

RAG embedding, 벡터 검색, 검색 UI, QLoRA/LoRA 학습, 모델 재학습, 자동 gold 승인 기능은 구현하지 않았다.

향후 RAG 또는 QLoRA를 도입할 경우에도 다음을 지킨다.

1. dev/eval split을 독립적으로 유지하고 eval 방송의 gold, review 문구, 정답 timestamp를 학습 또는 retrieval corpus에 넣지 않는다.
2. 원본 asset SHA와 시간축 lineage를 유지해 프레임/STT/annotation이 같은 방송을 가리키는지 검증한다.
3. provisional AI prediction과 human-reviewed gold를 별도 provenance로 보관하며, prediction을 gold로 승격하지 않는다.
4. 학습 데이터, 검증 데이터, 평가 데이터 및 모델 artifact를 명시적으로 분리해 누수를 방지한다.

## 실행

```powershell
python D:\data\kbc\v4\build_catalog.py
# 또는 특정 run:
python D:\data\kbc\v4\build_catalog.py --run-dir D:\data\kbc\v4\runs\baseline_20261103
```

출력은 `D:\data\kbc\v4\catalog.sqlite` 및 해당 run의 `catalog_manifest.json`이다.
