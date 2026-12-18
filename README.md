# Bank Account Fraud Detection

은행계좌 개설 신청의 사기를 탐지하는 개인 머신러닝 연구 프로젝트입니다. 황정현이 공식 BAF Base 100만 건의 데이터 검증부터 PyTorch 모델 구현, 실험 설계, 최종 평가와 예측 근거 분석까지 수행했습니다.

사기가 드문 데이터에서는 높은 정확도만으로 탐지 품질을 판단하기 어렵습니다. 이 프로젝트는 손실함수와 신경망 구조의 변경 효과를 비교하고, 정상 신청의 오탐 부담을 고려해 사기 탐지 성능을 평가합니다. 모델이 탐지하거나 놓친 사례의 예측 근거도 함께 분석했습니다.

[결과 요약 보고서 PDF](docs/reports/심층학습프로젝트_결과보고서_황정현.pdf)에서 연구 방법과 최종 결과를 2쪽으로 확인할 수 있습니다. 그래프와 시각적 설명은 [최종 발표 PDF](docs/presentations/심층학습프로젝트_최종발표_황정현.pdf), 실험 설계와 수치의 상세 근거는 [상세 연구 보고서](docs/final-report.md)에 있습니다.

## 수행 범위

| 과제 | 구현과 검증 |
|---|---|
| 데이터 누수 방지 | 실제 스키마와 특수 결측값을 검증하고, 시간 분할과 Train 전용 전처리를 구현했습니다. |
| 모델과 학습 방법 비교 | MLP·Residual MLP·FT-Transformer와 BCE·Weighted BCE·Focal Loss·Random Oversampling을 조합한 여섯 실험을 구현했습니다. |
| 실험과 재현 | 공통 학습 조건 비교, Validation 기반 학습률 선정, 세 시드 반복과 고정 임계값의 Test 평가를 수행했습니다. 설정·체크포인트·실행 기록을 연결했습니다. |
| 오류와 예측 근거 분석 | 사기 탐지·누락과 정상 오탐·정상 판정을 비교하고, Captum Integrated Gradients로 특성 기여도와 개별 사례를 설명했습니다. |

## 주요 결과

Validation에서 선정한 FT-Transformer가 비교한 여섯 모델 중 가장 높은 Test 평균 Average Precision과 ROC-AUC를 기록했습니다. Average Precision은 Precision과 Recall의 관계를 요약하는 순위 지표이며, 정확도를 뜻하지 않습니다.

| 실험 | 모델과 학습 방법 | 선정 학습률 | Test AP 평균 ± 표본 표준편차 | Test ROC-AUC 평균 |
|---|---|---:|---:|---:|
| B0 | MLP · BCE | 0.001 | 0.191077 ± 0.003840 | 0.885968 |
| E1 | MLP · Weighted BCE | 0.0003 | 0.196091 ± 0.002881 | 0.883693 |
| E2 | MLP · Focal Loss, 감마 0.5 | 0.001 | 0.190024 ± 0.001303 | 0.882855 |
| E3 | Residual MLP · Weighted BCE | 0.0003 | 0.194352 ± 0.001555 | 0.883818 |
| E4 | MLP · BCE · Random Oversampling | 0.0003 | 0.196102 ± 0.003252 | 0.886855 |
| E5 | FT-Transformer · Weighted BCE | 0.0001 | **0.218933 ± 0.001821** | **0.898054** |

시드는 42·43·44입니다. 학습률은 시드 42의 Validation AP로 선정한 뒤 고정했고, 선정 시드를 포함한 세 시드 결과를 보고했습니다. 전체 튜닝 이력과 학습 비용, 실험 범위는 [최종 연구 보고서](docs/final-report.md)에 정리했습니다. 표의 원본은 [Test 집계 CSV](results/reference/final-test/test_summary.csv)와 [학습률 선정 기록](results/reference/selected-lr-comparison/learning_rate_selection.json)입니다.

![선정 학습률의 Validation·Test AP 비교. 오차 막대는 세 시드의 표본 표준편차입니다.](results/reference/final-test/figures/validation_vs_test_ap.png)

정상 신청의 오탐률인 FPR과 실제 사기의 탐지율인 Recall도 함께 평가했습니다. 아래 상한은 **Validation에서 임계값을 정한 기준**이며, Test에는 그 임계값을 그대로 적용했습니다.

| FT-Transformer의 Validation FPR 상한 | 실제 Test FPR 평균 | Test Recall 평균 | Test Precision 평균 |
|---|---:|---:|---:|
| 1% | 0.825% | 24.463% | 30.735% |
| 5% | 4.069% | 52.918% | 16.301% |

다른 모델과 실제 Test FPR이 다르므로 Recall만으로 탐지 성능의 우열을 판단하지 않습니다. [전체 운영 지표](results/reference/final-test/report.md)에 시드별 편차와 혼동행렬을 보관했습니다.

최종 모델의 오류 분석에서는 Test 전체의 특성을 비교하고, Integrated Gradients로 중복을 제외한 658건의 예측을 설명했습니다. 설명 대상은 확률 변환 전의 사기 점수인 logit이며, 원핫·결측 표시 열의 기여도를 원래 특성별로 합쳤습니다. 별도의 [Validation 오탐률 분석](results/reference/threshold-sensitivity/report.md)에서는 상한 1~5%의 추가 탐지와 정상 오탐 부담을 비교했습니다. 3%는 건당 오류 비용이 일정하고 합산된다는 모형에서 비용 비율에 따라 검토할 후보이며, 기존 Test 임계값은 바꾸지 않았습니다.

## 데이터와 비교 방법

실제 검증한 Base.csv는 1,000,000행·32열이며 사기 11,029건, 사기 비율 1.1029%입니다. [검증 결과](results/reference/baf-base/)에 스키마와 월별 통계, 결측 분석과 특성 대응을 저장했습니다.

| 분할 | month | 신청 건수 | 사기 건수 | 용도 |
|---|---|---:|---:|---|
| Train | 0~5 | 794,989 | 8,151 | 전처리 기준과 모델 가중치를 학습합니다. |
| Validation | 6 | 108,168 | 1,450 | 설정·체크포인트·임계값을 선정합니다. |
| Test | 7 | 96,843 | 1,428 | 선택을 고정한 뒤 최종 평가합니다. |

정답 `fraud_bool`과 시간 `month`는 입력에서 제외합니다. 수치형은 Train 중앙값으로 대치하고 Train에서 fit한 StandardScaler로 변환합니다. 결측 표시 열과 이진형, 원핫 열은 0/1을 유지하며 변환 후 입력은 57개입니다. Random Oversampling은 Train에만 적용합니다.

먼저 모든 모델의 학습률을 0.001로 맞춰 비교했습니다. 이어 모델마다 세 학습률 후보를 Validation에서 비교하고 선정한 학습률로 반복했습니다. 두 비교는 [공통 학습률 보고서](results/reference/fixed-lr-comparison/report.md)와 [선정 학습률 보고서](results/reference/selected-lr-comparison/report.md)에 구분했습니다. Test로 모델이나 임계값을 선택하지 않았습니다.

FT-Transformer는 공통 전처리 입력을 사용하기 위해 원핫 열도 각각 수치 토큰으로 처리한 구현입니다. 원 논문의 범주형 임베딩과 모든 최적화 설정을 그대로 재현한 실험으로 해석하지 않습니다.

## 빠른 시작

Python 3.11~3.14를 지원합니다. 다음은 로컬 CPU/MPS 환경의 설치와 테스트 명령입니다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[dev,xai]'
python -m pytest -q
python -m pip check
```

데이터 전처리만 필요하면 `python -m pip install '.[dev]'`로 설치합니다. 학교 CUDA 환경은 GPU·드라이버와 사용 규칙을 확인한 뒤 호환 PyTorch를 설치합니다. 장치는 CUDA, MPS, CPU 순서로 자동 감지하며 `--device`로 지정할 수 있습니다.

공식 [Kaggle 배포처](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)에서 **Base 버전**을 받아 `data/raw/Base.csv`에 둡니다. Git으로 복제한 저장소에는 데이터와 모델 가중치가 포함되어 있지 않습니다.

```bash
# 실제 데이터의 스키마와 통계를 검사합니다.
baf-data --config configs/phase1.toml --audit-only --report-dir results/phase1/audit

# 전체 데이터의 시간 분할과 전처리를 수행합니다.
baf-data --config configs/phase1.toml

# 작은 표본에서 학습 동작을 확인합니다.
baf-train --config configs/b0.toml --device auto --smoke --batch-size 256 --epochs 2 --run-name local-b0-check
```

전처리·학습 출력이 이미 있으면 새 출력 경로나 실행 이름을 사용합니다. `--smoke`의 지표는 기능 확인용이며 위 전체 데이터 성능표와 구분합니다.

<a id="mlp-학습"></a>

## 학습과 평가 재현

[실행과 재현 방법](docs/reproduction.md)에 학습 재개, 모델별 실행, 학습률 탐색, Validation·Test 평가와 XAI 명령을 정리했습니다. `configs/b0.toml`부터 `configs/e5.toml`은 공통 조건의 기본 설정이며, E2의 보고된 감마 0.5는 CLI로 지정합니다. 모델별 선정 학습률은 위 선정 기록을 사용합니다.

## 프로젝트 구성

```text
bank-account-fraud-detection/
├── src/baf/                 # 데이터·모델·학습·평가·XAI 구현
├── configs/                 # 전처리와 실험별 설정
├── scripts/                 # 데이터·환경 확인 진입점
├── tests/                   # 합성 데이터 기반 핵심 기능 검증
├── docs/                    # 연구 보고서·재현 절차·발표 자료
├── results/reference/       # 공개 집계·검증 기록·그래프
├── results/midterm/         # 초기 네 모델의 Validation 분석 기록
├── data/                    # 원본·전처리 데이터, Git 추적 제외
└── checkpoints/             # 모델 가중치·학습 로그, Git 추적 제외
```

코드와 설정, 결과 파일의 경로는 실행 기록과 해시 검증에 연결되어 있습니다. 원본 데이터·전처리 배열·체크포인트·행별 예측·기여도는 Git에서 제외하고, 집계 결과와 그래프를 보관합니다. 새 재현 결과는 기존 공개 집계를 덮어쓰지 않는 별도 출력 경로에 저장합니다.

설치·실행 중 생기는 빌드 사본과 캐시는 소스와 구분해 정리합니다. 보존할 파일과 삭제 가능한 생성 파일은 [로컬 파일 정리 기준](docs/project-status.md#로컬-파일-정리)에 설명했습니다.

| 문서 | 내용 |
|---|---|
| [결과 요약 보고서 PDF](docs/reports/심층학습프로젝트_결과보고서_황정현.pdf) | 연구 방법·최종 성능·운영 효율과 예측 근거를 2쪽으로 요약했습니다. |
| [상세 연구 보고서](docs/final-report.md) | 연구 질문·실험 설계·최종 결과와 해석의 상세 근거를 정리했습니다. |
| [실행과 재현 방법](docs/reproduction.md) | 설치·데이터 처리·학습·평가·XAI 실행 절차를 안내합니다. |
| [프로젝트 파일과 실험 기록](docs/project-status.md) | 코드 역할과 단계별 결과의 위치를 안내합니다. |

## 발표 자료

전체 실험과 최종 결과는 최종 발표 자료에 정리했습니다. 주제·중간 발표는 연구 과정을 확인하는 참고 자료입니다.

| 자료 | 용도 |
|---|---|
| **[최종 발표 PDF](docs/presentations/심층학습프로젝트_최종발표_황정현.pdf)** | 전체 비교 실험과 최종 Test 평가, 예측 근거 분석을 확인합니다. |
| [주제 발표 PDF](docs/presentations/심층학습프로젝트_주제발표_황정현.pdf) | 초기 문제 정의와 연구 계획을 확인합니다. |
| [중간 발표 PDF](docs/presentations/심층학습프로젝트_중간발표_황정현.pdf) | 당시의 Validation 실험과 초기 예측 근거 분석을 확인합니다. |

## 데이터 출처와 사용 조건

Jesus et al. (2022), [Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation](https://arxiv.org/abs/2211.13358), NeurIPS Datasets and Benchmarks의 BAF Base를 사용했습니다. 공식 자료는 [Feedzai 저장소](https://github.com/feedzai/bank-account-fraud)에 있습니다.

공식 datasheet와 Kaggle의 라이선스 표기 차이에 대한 확인 기록은 [데이터 사용 조건](docs/reproduction.md#데이터-사용-조건)에 보관했습니다. 원본·전처리 데이터를 재배포하지 않으며, 재배포나 상업 이용은 배포자의 적용 조건을 확인해야 합니다.
