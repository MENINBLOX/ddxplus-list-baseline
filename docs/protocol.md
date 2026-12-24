# 평가 규칙과 방법

코드가 구현한 규칙을 말로 적은 문서다. 값은 `configs/protocol.yaml`과 `src/ddxkb/protocol.py`에 있다.

## 용어

| 이름 | 뜻 |
|---|---|
| evidence | DDXPlus의 증상과 병력. 이진 208개, 범주형 10개, 다중선택 5개 |
| 공개 목록 (KB) | 질환 49개마다 공개된 evidence 목록. 확률 없이 포함 여부만 있다 |
| 정확도 (`gtpa1`) | 마지막 1위 질환이 정답 질환인 환자의 비율. 1위가 k개 질환의 동점이면 1/k점 |
| `gtpa1_official` | DDXPlus 공식 코드의 정의로 계산한 정확도 |
| evidence 수 (`il`) | 초기 evidence를 포함해 모은 evidence의 수. 최대 31 |
| T | 공식 test 전체 134,529명. T-dedup은 train에 기록이 같은 환자가 있는 1,989명을 뺀 것, T-streambench는 StreamBench가 쓰는 1,764명 |

## 문답 규칙

- 에이전트는 초기 evidence 1개를 받고 시작해 최대 30개까지 묻는다. 같은 질문은 다시 묻지 않는다.
- 이진 evidence는 기록되어 있으면 "예"다. 범주형은 값 하나를, 다중선택은 값을 모두 알려 준다. 기록되지 않았거나 기록된 값이 기본값이면 "아니오"다.
- 하위 질문은 상위 질문과 무관하게 물을 수 있고, 한 질문의 답으로 다른 질문의 답을 채우지 않는다. 답을 채우는 규칙(CASANDE 공개 코드의 암묵 응답)은 민감도 분석(`hierarchy.json`)으로 평가한다.

## 에이전트

- **P1.** 목록에 있는 evidence가 "예"일 확률은 α, 없는 evidence는 ε다. 사전확률은 균등하고 답은 이진으로 받는다. 나이와 성별은 쓰지 않는다.
- **P2.** 사전확률과 우도를 train 빈도로 추정하고 1을 더해 평활한다. 답(이진, 값)과 사전확률의 나이·성별 사용 여부에 따라 네 판이다.
- 두 에이전트는 기대 정보이득이 가장 큰 질문을 고른다. 1위 확률이 τ = 0.99 이상이거나, 남은 정보이득이 1e-6 nats 미만이거나, 질문이 30개가 되면 멈춘다.
- **B-BED.** BED 공개 코드(Casande-RL `Baselines/BED`)의 규칙을 옮긴 재구현이다. 같은 저장소의 train 통계 파일을 읽고, 답은 BED의 시뮬레이터가 준다. 이 시뮬레이터는 정답 질환의 목록에 있는 범주형·다중선택 evidence를 기본값이라도 양성으로 답한다. 효용이 0.01 미만이면 멈춘다. 원 코드와의 대조는 `reference/casande_bed/run_original.py`와 `tests/test_bed.py`에 있다.

## 설정

- validation에서 고른 값은 P1의 α와 ε뿐이다. 후보는 α 0.3, 0.5, 0.7과 ε 1e-2, 1e-3, 1e-4의 9개다. 정확도를 퍼센트 소수 둘째 자리에서 비교해 가장 높은 것을 고르고, 같으면 평균 evidence 수가 적은 것을 고른다. 고른 값은 α = 0.5, ε = 1e-4다.
- τ와 P2의 평활 값은 고르지 않고 고정했다. 다른 τ(0.9, 0.95, 0.999)와 평활 값의 결과는 민감도로 보고한다.

## 요소 분석과 기준선 (validation)

| 이름 | 바꾼 것 | 파일 |
|---|---|---|
| A1 | "예"만 또는 "아니오"만 사후확률에 반영 | `ablations.json` |
| A2 | 사전확률을 train의 질환 빈도로 | `ablations.json` |
| A3 | ε | `ablations.json` |
| A4 | 하위 질문의 처리 | `ablations.json` |
| A5 | 후보 질환의 목록에 가장 많이 든 evidence를 묻기 | `ablations.json` |
| A6 | P2의 응답을 값 단위로 | `ablations.json` |
| B0 | 질문 없이 답하기 | `baselines.json` |
| B1 | 모든 evidence의 답을 질문 없이 주기 | `baselines.json` |
| B2 | 후보 질환의 목록 안에서 무작위로 묻기 (시드 5개) | `baselines.json` |
| B6 | train에서 양성이 많은 evidence부터 묻기 | `baselines.json` |

## 사후 분석

주 결과를 본 뒤에 설계한 분석이다. validation에서 먼저 하고 test에서 했으며, 이 결과로 설정을 바꾸지 않았다.

- **목록 밖 양성 evidence (`off_list.json`).** 환자마다 정답 질환의 목록에 없는 이진 evidence를 1개 또는 3개 무작위로 골라 기록에 "예"로 넣는다. 에이전트가 그 항목을 물을 때에만 드러난다. 난수는 시드와 환자의 행 번호로 정해져 실행 순서와 무관하다. 넣은 항목을 물은 환자는 넣기 전과 후에 같고, 묻지 않은 환자의 결과는 바뀌지 않는다. 실행할 때 두 가지를 검사한다.
- **BED의 응답 규칙 (`bed_official.json`).** 공식 규칙의 답을 주고 "아니오"의 확률을 네 가지로 정한다.
  - `list_consistent`: 목록에 없는 질환은 늘 기본값으로 답한다고 확률표를 맞추고 질문 선택에도 쓴다. 논문의 "공식 규칙 적용판"이다.
  - `default_value`: 답의 확률은 위와 같고 질문은 원래 확률표로 고른다.
  - `uninformative`: "아니오"에서 정보를 얻지 않는다.
  - `literal`: BED의 확률표와 음성 처리를 그대로 쓴다.
- **종료 조건의 교환 (`bed_official.json`).** P2를 BED의 기준(정보이득 0.01 nats)에서, BED를 1위 확률 0.99에서 멈춘다.
- `answer_rule.json`, `uniqueness.json`, `errors.json`은 validation에서만 한 보충 분석이다.

## test 세트를 읽는 조건

test 세트는 기본으로 읽히지 않는다. `run_eval`과 `run_posthoc`만 읽고, 환경변수 `DDXKB_UNSEAL=1`이 있어야 시작한다. 두 실행기는 설정을 `configs/protocol.yaml`에서만 받는다. 시작하기 전에 이 파일의 digest, validation에서 고른 설정, 코드의 상수, 자료 파일과 매니페스트의 SHA-256이 모두 맞는지 검사하고 하나라도 다르면 멈춘다. validation 실행기는 `DDXKB_UNSEAL`이 있으면 시작하지 않는다.

`run_posthoc`은 P1, P2 이진, P2 값, B-BED를 다시 돌려 `run_eval`의 결과와 환자 단위로 같을 때에만 결과를 쓴다. 저장된 결과가 든 `results/`에는 어느 실행기도 쓰지 않는다.

## 통계

정확도에는 Wilson 95% 신뢰구간을, 평균 evidence 수와 같은 환자에서 구한 차이에는 환자를 복원추출한 bootstrap 2,000회의 95% 신뢰구간을 붙인다. 다중비교는 보정하지 않는다.
