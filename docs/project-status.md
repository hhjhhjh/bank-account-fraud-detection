# 프로젝트 파일과 실험 기록

연구 결과는 [최종 연구 보고서](final-report.md), 실행 절차는 [실행과 재현 방법](reproduction.md)에 정리했습니다. 이 문서는 코드의 역할과 실험 근거의 위치를 안내합니다. 기존 링크를 유지하기 위해 파일명은 `project-status.md`를 사용합니다.

## 코드와 설정

| 역할 | 구현 | 설정 |
|---|---|---|
| 스키마·시간 분할·데이터 검증 | `src/baf/schema.py`, `data.py`, `audit.py`, `cli.py`에서 처리합니다. | `configs/phase1.toml`에서 경로와 청크 크기를 지정합니다. |
| Train 전용 전처리 | `src/baf/preprocessing.py`에서 처리합니다. | 전처리 규칙은 `schema.py`와 함께 정의합니다. |
| 모델·손실함수·샘플링 | `src/baf/models.py`, `ft_transformer.py`, `losses.py`, `sampling.py`에서 구현합니다. | `configs/b0.toml`과 `configs/e1.toml`부터 `e5.toml`까지 사용합니다. |
| 학습·조기 종료·체크포인트 복구 | `src/baf/train.py`에서 처리합니다. | 개별 모델 설정과 CLI 인자로 지정합니다. |
| 학습률 탐색·선정·반복 | `src/baf/lr_search.py`에서 처리합니다. | `configs/learning-rate-search.toml`을 사용합니다. |
| 공통·선정 학습률 Validation 평가 | `src/baf/evaluation.py`, `selected_validation.py`에서 처리합니다. | `configs/fixed-lr-validation.toml`, `selected-lr-validation.toml`을 사용합니다. |
| 고정 임계값의 Test 평가 | `src/baf/final_test.py`에서 처리합니다. | `configs/final-test.toml`을 사용합니다. |
| 오류·Integrated Gradients 분석 | `src/baf/final_analysis.py`에서 처리합니다. | `configs/final-analysis.toml`을 사용합니다. |
| Validation 오탐률 상한 분석 | `src/baf/threshold_sensitivity.py`에서 처리합니다. | `configs/threshold-sensitivity.toml`을 사용합니다. |
| 그래프·환경 확인 | `src/baf/*_plots.py`, `runtime.py`에서 처리합니다. | 각 명령의 `--help`와 재현 문서를 참조합니다. |

`scripts/prepare_data.py`와 `scripts/check_environment.py`는 데이터·환경 CLI의 Python 진입점입니다. 테스트는 `tests/`에서 작은 합성 데이터로 수행합니다. 테스트 실행이 실제 데이터 학습이나 최종 성능 재측정을 뜻하지는 않습니다.

## 실험 결과의 위치

| 기록 | 근거 |
|---|---|
| 실제 Base 스키마·결측·시간 분할 | [데이터 검증 결과](../results/reference/baf-base/)에 통계·특성 대응과 그래프를 보관합니다. |
| MLP 손실함수와 감마 탐색 | [손실함수 비교 보고서](../results/reference/mlp-loss-comparison/report.md)에 초기 학습과 반복 결과를 보관합니다. |
| Weighted BCE MLP와 Residual MLP 비교 | [구조 비교 보고서](../results/reference/mlp-architecture-comparison/report.md)에 동일 손실 조건의 비교를 보관합니다. |
| 여섯 모델의 공통 학습률 비교 | [공통 조건 보고서](../results/reference/fixed-lr-comparison/report.md)에 학습률 0.001의 Validation 평가와 학습 비용을 보관합니다. |
| 모델별 학습률 선정과 세 시드 평가 | [선정 조건 보고서](../results/reference/selected-lr-comparison/report.md)에 후보·선정·반복과 임계값 고정을 기록합니다. |
| 최종 Test 평가 | [Test 보고서](../results/reference/final-test/report.md)에 AP·ROC-AUC·실제 FPR·Recall·Precision·F1과 혼동행렬을 보관합니다. |
| 최종 모델의 오류·XAI | [예측 근거 보고서](../results/reference/final-analysis/report.md)에 전체·판정 유형별·개별 설명과 기준점 민감도를 보관합니다. |
| 추가 Validation 운영 효율 | [오탐률 상한 보고서](../results/reference/threshold-sensitivity/report.md)에 상한 1~5%의 추가 탐지·오탐과 비용 조건을 보관합니다. |

각 보고서는 해당 실험 시점의 기록입니다. 본문에서 다음 작업을 설명하더라도 현재 결과를 확인할 때는 위 순서의 최종 평가와 분석을 참조합니다. 모델별 성능 수치를 이 문서에 중복 기재하지 않습니다.

`results/midterm/`은 초기 네 모델의 Validation 평가와 Weighted BCE MLP의 XAI를 보관하는 과거 기록입니다. `results/reference/oversampling-check.json`과 `ft-transformer-check.json`은 소규모 기능 검증이며 전체 데이터 성능 평가와 구분합니다. `configs/midterm.toml`, `src/baf/xai.py`, `xai_cohorts.py`, `midterm_plots.py`는 이 과거 분석을 재현하기 위해 유지합니다.

## 공개 결과와 로컬 산출물

Git에는 설정·집계 JSON/CSV·보고서·PNG/SVG를 보관합니다. `data/`와 `checkpoints/`, 행별 예측·기여도 NPZ, 실행 중 생성한 환경·검증 폴더는 `.gitignore`로 제외합니다. 학습 로그의 원본은 체크포인트 폴더에 두며, 공개 학습 집계는 비교 보고서의 CSV와 `training_runs.json`에 있습니다.

실험 기록은 코드·입력·체크포인트·결과의 해시로 연결됩니다. 소스나 설정, 결과 폴더를 이동하면 검증 경로가 달라질 수 있으므로 현재 경로를 유지합니다. 별도 재현 시에는 [새 출력 경로 안내](reproduction.md#선정-학습률-validation-평가)를 따릅니다.

SHAP, Precision@K·Recall@K와 CTGAN 데이터 증강은 실행하지 않은 후속 연구 후보입니다. 완료한 여섯 모델 비교와 최종 XAI의 결과에 포함하지 않습니다.

## 로컬 파일 정리

소스·설정·테스트·실험 근거는 보존하며, 설치와 실행 과정의 생성 파일을 구분해 정리합니다.

| 대상 | 정리 기준 |
|---|---|
| `build/`, `dist/` | 패키지 빌드 산출물이므로 배포 파일을 별도로 보관할 필요가 없다면 삭제할 수 있습니다. 소스는 `src/baf/`를 사용합니다. |
| `__pycache__/`, `.pytest_cache/`, `.DS_Store` | 실행 캐시와 Finder 설정이므로 삭제할 수 있습니다. 이후 실행이나 폴더 열기로 다시 생길 수 있습니다. |
| `src/*.egg-info/` | 설치 과정의 메타데이터이므로 현재 가상환경의 설치 방식을 확인한 뒤 정리합니다. 편집 가능 설치에서는 실행에 필요할 수 있습니다. |
| `.venv/` | 개발에 사용하는 설치 환경이므로 유지합니다. |
| `data/`, `checkpoints/`, 실험의 행별 예측·기여도 | 실제 학습과 결과 재현에 필요하므로 유지합니다. |
| 초기 비교·최종 평가·XAI의 집계와 그림 | 서로 다른 실험 근거이므로 유지합니다. PNG와 SVG도 표시용·벡터 편집용으로 구분합니다. |

`data/.gitkeep`, `checkpoints/.gitkeep`, `results/.gitkeep`는 파일 내용이 같아도 빈 폴더의 위치를 유지하는 역할이 달라 각각 보존합니다. 두 Python 실행 스크립트도 CLI와 별도로 소스에서 실행할 수 있는 진입점이므로 유지합니다.
