# ddxplus-list-baseline

공개된 질환별 목록만 쓰는 에이전트가 DDXPlus의 대화형 진단 과제에서 정답 질환을 얼마나 맞히는지 재는 코드와 결과다.
논문 「공개 질환 목록만으로 얻는 DDXPlus 대화형 진단의 정확도」(스마트미디어저널 투고 예정)의 모든 수치가 여기서 나온다.

- 확률 없이 공개된 증상·병력 목록만 쓰는 베이지안 에이전트(P1)는 공식 test 134,529명의 98.44%에서 정답 질환을 맞힌다.
- 이 정확도는 정답 질환의 목록 밖 증상을 가진 환자가 없다는 합성 자료의 성질에 기댄다. 그런 증상을 하나 넣으면 그것을 물은 환자의 정확도는 95.8%에서 18.7%로 떨어진다.
- train 빈도를 쓰는 에이전트(P2)와 BED 기준선의 재구현, BED 시뮬레이터의 응답 규칙이 점수에 주는 영향도 함께 잰다.

**In English.** Code and results for the manuscript "Accuracy of interactive diagnosis in DDXPlus from public disease lists
alone" (Juyoung Kim, Hojun Yu, Jonghyung Park), prepared for submission to Smart Media Journal. It measures how far the
public disease lists of DDXPlus solve its interactive diagnosis task. A Bayesian agent that uses only the published symptom
and antecedent lists identifies the true disease in 98.44% of the 134,529 official test patients. This rests on a property
of the synthetic data: after one symptom outside the list of the true disease is added to each record, accuracy among the
patients asked about it falls from 95.8% to 18.7%. The repository also holds a frequency-based agent, a re-implementation of
the BED baseline and its evaluation under the official answer rules. Everything can be rerun from DDXPlus version 14 with
the commands below; the rules are described in [docs/protocol.md](docs/protocol.md) (Korean).

## 구성

| 경로 | 내용 |
|---|---|
| `src/ddxkb/` | 에이전트, 환자 시뮬레이터, 평가 지표, 실행기 |
| `configs/protocol.yaml` | 고른 설정과 고정한 값, 자료 파일의 SHA-256 |
| `manifests/` | test 세트와 두 부분집합의 행 번호와 해시 |
| `reference/` | BED 공개 코드의 통계 파일(MIT), 자료의 성질과 환자 특성을 재는 스크립트 |
| `results/` | 논문의 결과. `validation/`, `test/`, 환자별 결과는 각 `patients/` |
| `scripts/` | 자료 받기, 결과 비교, 논문 수치 출력, 그림 1 |
| `docs/protocol.md` | 평가 규칙, 에이전트, 분석의 정의와 용어 |

## 자료

DDXPlus는 이 저장소에 넣지 않았다. [figshare 20043374](https://doi.org/10.6084/m9.figshare.20043374.v14)의 **14판**을 쓴다. 15판은 evidence의 코드가 바뀌어 BED 통계 파일과 맞지 않으므로 쓸 수 없다.

| 파일 (`data/ddxplus/`) | SHA-256 |
|---|---|
| `release_conditions.json` | `0e934757b62b8b19b8db2d902a0297ce12c4473a24f9e48f5f3e5d3e5e0d7ac4` |
| `release_evidences.json` | `cf1eec3835524a35ff63a20b60ceb60d60b5a4c81d346753f030230ff8c59b77` |
| `release_train_patients.csv` | `1bb2376feefa2d703123c4b29ce80f9ebab12211d0422490d1015c85ae4388f9` |
| `release_validate_patients.csv` | `000e632bc5216b3cbd98d89d3976de1342906a887029f4049db4bbac8907b3bd` |
| `release_test_patients.csv` | `c44c346ed6af1e097c36957b1145aaae8ba3f8f7e94a221f511b76d676a111ef` |

## 실행

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요하다. 논문의 수치만 보려면 자료 없이 첫 명령만 실행한다.

```sh
# 저장된 결과에서 논문의 표와 본문 수치를 출력
python3 scripts/manuscript_numbers.py

# 환경과 자료
uv sync --frozen
python3 scripts/download_data.py

# validation: 설정 선택, 절제, 기준선, 보충 분석 → outputs/validation
uv run python -m ddxkb.run_dev --stage all --workers 20

# test: 주 결과, 이어서 사후 분석 → outputs/test
DDXKB_UNSEAL=1 uv run python -m ddxkb.run_eval --workers 20
DDXKB_UNSEAL=1 uv run python -m ddxkb.run_posthoc --workers 20

# 자료의 성질과 환자 특성
uv run python reference/dataset_properties.py --out outputs/dataset_properties.json
uv run python reference/patient_characteristics.py

# 저장된 결과와 값 단위로 비교
python3 scripts/compare_results.py outputs/validation results/validation
python3 scripts/compare_results.py outputs/test results/test

# 그림 1 (한글 글꼴 파일을 둘째 인자로 준다)
uv run --with matplotlib python scripts/figure1.py figure1.png FONT_FILE
```

test 세트는 `DDXKB_UNSEAL=1`이 없으면 읽히지 않고, test 실행기는 설정을 `configs/protocol.yaml`에서만 받는다. 조건은 [docs/protocol.md](docs/protocol.md)에 있다. `--limit 2000`을 붙이면 validation의 앞 환자만으로 빠르게 시험한다.

검사는 `uv run ruff check src tests scripts`, `uv run mypy src tests`, `uv run pytest -q`로 한다. DDXPlus가 없으면 실제 자료를 쓰는 시험은 건너뛴다.

## 논문과 결과 파일

`scripts/manuscript_numbers.py`가 아래 파일을 읽어 표와 본문 수치를 같은 순서로 출력한다.

| 논문 | 결과 파일 |
|---|---|
| 표 1, 그림 1 | `results/test/main.json` |
| 표 2 | `results/test/bed_official.json` |
| 표 3 | `results/validation/ablations.json`, `results/validation/baselines.json` |
| 표 4 | `results/test/off_list.json` |
| 표 5의 이 연구 행 | `results/test/main.json` (다른 행은 인용한 논문의 값) |
| 데이터셋의 성질 | `results/dataset_properties.json`, `results/{validation,test}/properties.json`, `manifests/T-dedup.json` |
| 후보 설정과 종료 임계 | `results/validation/configs_tried.jsonl`, `results/test/main.json`의 `tau_sensitivity` |
| P1·P2·BED의 짝비교 | `results/test/main.json`의 `ladder`, `results/test/bed_official.json`의 `comparisons` |
| BED 시뮬레이터와 공식 규칙의 답 차이 | `results/test/baselines.json`의 `B-BED.answer_differences` |
| 암묵 응답 | `results/test/hierarchy.json` |
| StreamBench 표본 | `results/test/main.json`의 `subsets.T-streambench` |

## 기여자

- 김주영 (Juyoung Kim), Meninblox, Inc.
- 유호준 (Hojun Yu), Seoul National University Hospital. 정답 질환의 목록 밖 증상을 넣는 시험과, BED의 확률표까지 공식 응답 규칙에 맞춘 비교를 제안하고 분석했다.
- 박종형 (Jonghyung Park), Meninblox, Inc.

## 출처

- DDXPlus: Fansi Tchango 외, NeurIPS 2022 Datasets and Benchmarks. `results/`의 환자별 결과는 이 자료의 행 번호와 코드를 담는다.
- `reference/casande_bed/ddxplus_bed_stats_4.json`: [mila-iqia/Casande-RL](https://github.com/mila-iqia/Casande-RL)의 `Baselines/BED`. 그 저장소의 MIT 라이선스가 같은 폴더의 `LICENSE`에 있다.
