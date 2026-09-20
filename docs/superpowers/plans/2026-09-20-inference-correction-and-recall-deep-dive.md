# 추론 보정 및 회수 데이터 심화 분석 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stage 1-A의 추론을 과대산포·군집상관에 대해 올바르게 보정하고, 추가 데이터 없이
회수 데이터 내부 비교로 HACCP 인증의 실효성 증거를 확보한다.

**Architecture:** 두 갈래로 나뉜다. (A) 기존 `stage1a_did.py`의 추정 함수에 분산모수 추정과
강건 표준오차 옵션을 추가하고, 여러 설정을 나란히 비교하는 표를 산출한다. (B) 회수 사유를
HACCP 위해요소 분류 체계로 매핑하는 신규 전처리 모듈과, 회수 등급을 순서형 종속변수로 두는
신규 분석 모듈을 만든다. 두 갈래는 독립이며 `scripts/run_stage1.py`에서 합류한다.

**Tech Stack:** Python 3.12, pandas, statsmodels (GLM, OrderedModel), scipy.stats, pytest

**Spec:** 이 계획의 근거는 `devlog/8.첫-분석결과와-해석.md`(추론 결함 진단)와
`devlog/9.한계-정리와-다음-검증방향.md`(방향 후보와 평가)에 있다. 아래 "확정된 설계 결정"이
그중 채택된 것이다.

## 확정된 설계 결정

1. **기획서 서사는 2단 구성.** 1부 = 지역 집계로는 HACCP 효과를 식별할 수 없음을 입증,
   2부 = 회수 데이터 내부 비교로 우회. 따라서 Stage 1-A는 "결과를 만들어내는" 것이 아니라
   **"한계를 정직하게 보여주는"** 것이 목적이다. 여러 설정의 결과를 숨기지 않고 나란히
   제시한다.
2. **추가 데이터 수집은 이번 범위에서 제외.** 인구(KOSIS), 업체 모집단(localdata),
   기상 데이터는 확보되지 않았으므로 이에 의존하는 분석은 만들지 않는다.
3. **월 단위 패널 재구성은 이번 범위에서 제외.** 설명변수가 연 단위인 한 식별 문제는
   남으므로 우선순위에서 밀린다.
4. **업종(`businesstypeNm`)별 패턴 분석은 이번 범위에서 제외.** 회수 데이터 쪽의
   품목유형(`PRDLST_TYPE`)이 유사한 통제 역할을 하고, 인증 데이터의 업종을 회수 레코드에
   붙이려면 매칭 로직을 확장해야 해서 비용 대비 효용이 낮다.

## Global Constraints

- Python 인터프리터는 반드시 `.venv/Scripts/python.exe` (Python 3.12). 시스템 Python 3.14는
  네이티브 확장이 깨져 있다.
- **`import statsmodels.api` 절대 금지.** 깨진 `statsmodels.tsa.statespace` Cython 확장을
  끌어온다. 필요한 서브모듈만 직접 임포트한다:
  `from statsmodels.genmod.families import NegativeBinomial, Poisson`,
  `from statsmodels.genmod.generalized_linear_model import GLM`,
  `from statsmodels.miscmodels.ordinal_model import OrderedModel` (셋 다 임포트 확인 완료).
- **`issuedate` / `issueenddate`에 `pd.to_datetime()`을 쓰지 않는다.** "만료 없음" 센티널
  `2500-12-31`(269건)이 pandas Timestamp 상한(2262-04-11)을 넘어 `NaT`가 되고 행이 유실된다.
  반드시 `pd.to_numeric(col.astype(str).str.slice(0, 4), errors="coerce")` 방식을 쓴다.
- **한글 문자열 검증은 눈으로 하지 않는다.** Windows 터미널 출력 인코딩 때문에 정상 데이터도
  깨져 보인다. `==` 비교나 `ord()`로 확인한다.
- 테스트는 저장소 루트에서 `.venv/Scripts/python.exe -m pytest` 로 실행한다.
- 테스트 출력은 깨끗해야 한다. 새 경고가 뜨면 그것도 결함이다.
- 기존 테스트 40개는 계속 통과해야 한다.

---

## File Structure

| 파일 | 책임 | 갈래 |
|---|---|---|
| `src/analysis/stage1a_did.py` (수정) | 분산모수 추정, 강건 SE 옵션, 설정 비교표 | A |
| `src/preprocessing/company_match.py` (수정) | 인증 시점 조회 함수 추가 | B |
| `src/preprocessing/hazard_classify.py` (신규) | 회수 사유 → HACCP 위해요소 유형 매핑 | B |
| `src/analysis/stage1b_hazard.py` (신규) | 등급·위해요소 교차표, 검정, 순서형 회귀 | B |
| `scripts/run_stage1.py` (수정) | 신규 산출물 합류 | A+B |
| `tests/analysis/test_stage1a_did.py` (수정) | A 갈래 테스트 | A |
| `tests/preprocessing/test_hazard_classify.py` (신규) | 분류 규칙 테스트 | B |
| `tests/preprocessing/test_company_match.py` (수정) | 경과기간 조회 테스트 | B |
| `tests/analysis/test_stage1b_hazard.py` (신규) | B 갈래 분석 테스트 | B |

---

## Task 1: 음이항 분산모수 추정

**Files:**
- Modify: `src/analysis/stage1a_did.py`
- Test: `tests/analysis/test_stage1a_did.py`

**Interfaces:**
- Consumes: `build_design_matrix(panel)`, `fit_poisson(panel)` (기존)
- Produces: `estimate_nb_alpha(panel: pd.DataFrame) -> float`,
  `fit_negative_binomial(panel: pd.DataFrame, alpha: float | None = None)`
  (alpha가 None이면 `estimate_nb_alpha`로 추정한 값을 사용)

**배경:** 현재 `fit_negative_binomial`은 statsmodels 기본값 `alpha=1.0`을 쓴다. 실데이터의
Cameron-Trivedi 추정치는 0.1745로, 5.7배 과대 설정이다. 이 때문에 신뢰구간이 과도하게 넓어져
"유의하지 않다"는 잘못된 결론이 나왔다.

Cameron-Trivedi NB2 보조회귀 공식:

```
alpha_hat = Σ[((y - μ)² - y) / μ · μ] / Σ[μ²]
```

여기서 μ는 Poisson 적합값이다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/analysis/test_stage1a_did.py`에 추가한다. 기존 `_toy_panel()`을 재사용한다.

```python
def test_estimate_nb_alpha_returns_positive_finite_value():
    alpha = estimate_nb_alpha(_toy_panel())
    assert np.isfinite(alpha)
    assert alpha > 0


def test_fit_negative_binomial_uses_estimated_alpha_by_default():
    # alpha를 명시하지 않으면 추정값을 쓰므로, alpha=1.0을 강제한 적합과
    # 결과가 달라야 한다. 같다면 추정이 무시되고 있다는 뜻이다.
    panel = _toy_panel()
    auto = fit_negative_binomial(panel)
    forced = fit_negative_binomial(panel, alpha=1.0)
    assert auto.bse["log_haccp_count"] != forced.bse["log_haccp_count"]


def test_fit_negative_binomial_respects_explicit_alpha():
    panel = _toy_panel()
    a = fit_negative_binomial(panel, alpha=0.5)
    b = fit_negative_binomial(panel, alpha=0.5)
    assert a.bse["log_haccp_count"] == b.bse["log_haccp_count"]
```

임포트 줄에 `estimate_nb_alpha`를 추가한다.

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: FAIL — `ImportError: cannot import name 'estimate_nb_alpha'`

- [ ] **Step 3: 구현**

`src/analysis/stage1a_did.py`에 추가하고 `fit_negative_binomial`을 교체한다.

```python
def estimate_nb_alpha(panel: pd.DataFrame) -> float:
    """Cameron-Trivedi NB2 보조회귀로 음이항 분산모수를 추정한다.

    statsmodels의 GLM NegativeBinomial 족은 alpha를 추정하지 않고 기본값
    1.0을 쓴다. 실데이터에서 이 값은 크게 과대설정되어 신뢰구간을 부풀린다.
    """
    poisson_result = fit_poisson(panel)
    _, y = build_design_matrix(panel)
    mu = poisson_result.fittedvalues
    numerator = (((y - mu) ** 2 - y) / mu * mu).sum()
    denominator = (mu ** 2).sum()
    return float(numerator / denominator)


def fit_negative_binomial(panel: pd.DataFrame, alpha: float | None = None):
    if alpha is None:
        alpha = estimate_nb_alpha(panel)
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=NegativeBinomial(alpha=alpha)).fit()
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: PASS. 기존에 나오던 `ValueWarning: Negative binomial dispersion parameter
alpha not set` 경고가 **사라져야 한다.** 남아 있으면 alpha가 전달되지 않은 것이다.

- [ ] **Step 5: 커밋**

```bash
git add src/analysis/stage1a_did.py tests/analysis/test_stage1a_did.py
git commit -m "feat(stage1a): estimate NB dispersion parameter instead of defaulting to 1.0"
```

---

## Task 2: 강건 표준오차 옵션

**Files:**
- Modify: `src/analysis/stage1a_did.py`
- Test: `tests/analysis/test_stage1a_did.py`

**Interfaces:**
- Consumes: `build_design_matrix(panel)` (기존)
- Produces: `fit_poisson(panel, *, scale=None, cluster=False)`,
  `fit_negative_binomial(panel, alpha=None, *, cluster=False)`
  - `scale="X2"` → 준포아송(과대산포 보정)
  - `cluster=True` → 시도 수준 군집-강건 공분산

**배경:** 실데이터 과대산포 비율은 143.21(Pearson chi2/dof)로, Poisson 표준오차가 약 12배
과소추정된다. 또 같은 시도의 연도별 관측치는 독립이 아니므로 군집-강건 SE가 필요하다.
셋 다 이 환경에서 동작함을 확인했다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_fit_poisson_quasi_scale_widens_standard_errors():
    panel = _toy_panel()
    naive = fit_poisson(panel)
    quasi = fit_poisson(panel, scale="X2")
    assert quasi.params["log_haccp_count"] == pytest.approx(
        naive.params["log_haccp_count"]
    )
    assert quasi.bse["log_haccp_count"] != naive.bse["log_haccp_count"]


def test_fit_poisson_cluster_changes_standard_errors_not_coefficients():
    panel = _toy_panel()
    naive = fit_poisson(panel)
    clustered = fit_poisson(panel, cluster=True)
    assert clustered.params["log_haccp_count"] == pytest.approx(
        naive.params["log_haccp_count"]
    )
    assert clustered.bse["log_haccp_count"] != naive.bse["log_haccp_count"]


def test_fit_negative_binomial_accepts_cluster():
    panel = _toy_panel()
    result = fit_negative_binomial(panel, cluster=True)
    assert np.isfinite(result.bse["log_haccp_count"])
```

파일 상단에 `import pytest`를 추가한다.

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: FAIL — `TypeError: fit_poisson() got an unexpected keyword argument 'scale'`

- [ ] **Step 3: 구현**

군집 식별자는 패널의 `sido` 컬럼에서 만든다. **설계행렬의 인덱스로 패널을 다시 인덱싱**해
군집 배열 길이가 설계행렬 행 수와 항상 일치하게 한다. (Task 3에서 시차 설정이 들어오면
설계행렬의 행이 패널보다 적어지므로, 지금부터 이 방식으로 두면 시그니처를 바꾸지 않아도
된다.)

```python
def _cluster_groups(panel: pd.DataFrame, X: pd.DataFrame):
    return panel.loc[X.index, "sido"].astype("category").cat.codes.to_numpy()


def _fit_kwargs(panel: pd.DataFrame, X: pd.DataFrame, scale, cluster: bool) -> dict:
    kwargs = {}
    if scale is not None:
        kwargs["scale"] = scale
    if cluster:
        kwargs["cov_type"] = "cluster"
        kwargs["cov_kwds"] = {"groups": _cluster_groups(panel, X)}
    return kwargs


def fit_poisson(panel: pd.DataFrame, *, scale=None, cluster: bool = False):
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=Poisson()).fit(**_fit_kwargs(panel, X, scale, cluster))


def fit_negative_binomial(panel: pd.DataFrame, alpha: float | None = None,
                          *, cluster: bool = False):
    if alpha is None:
        alpha = estimate_nb_alpha(panel)
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=NegativeBinomial(alpha=alpha)).fit(
        **_fit_kwargs(panel, X, None, cluster)
    )
```

주의: `estimate_nb_alpha`는 내부에서 `fit_poisson(panel)`을 기본 인자로 호출하므로
무한 재귀가 생기지 않는다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add src/analysis/stage1a_did.py tests/analysis/test_stage1a_did.py
git commit -m "feat(stage1a): add quasi-Poisson and cluster-robust standard error options"
```

---

## Task 3: 설정 비교표와 시차 설정

**Files:**
- Modify: `src/analysis/stage1a_did.py`
- Modify: `scripts/run_stage1.py`
- Test: `tests/analysis/test_stage1a_did.py`

**Interfaces:**
- Consumes: Task 1·2의 `fit_poisson`, `fit_negative_binomial`, `association_summary`
- Produces: `build_design_matrix(panel, lag: int = 0)`,
  `specification_table(panel: pd.DataFrame) -> pd.DataFrame`
  (컬럼: `spec, coef, se, ci_low, ci_high, pvalue, irr, n`)

**배경:** 기획서 1부의 핵심 메시지는 "설정에 따라 결론이 흔들린다"는 것이므로, 하나의
숫자가 아니라 여러 설정을 나란히 보여주는 표가 산출물이어야 한다. 또 인증이 같은 해
결과에 즉시 영향을 준다는 가정은 비현실적이므로 1년 시차 설정을 함께 제시한다.

실데이터 패널에는 이미 `haccp_count_prev` 컬럼이 있다(첫 연도는 NaN). **`_toy_panel()`에는
없으므로 이 태스크에서 추가해야 한다.**

- [ ] **Step 1: 토이 패널에 이전연도 컬럼 추가 + 실패하는 테스트 작성**

먼저 `_toy_panel()`에 `haccp_count_prev`를 추가한다. 이걸 빼먹으면 `specification_table`
테스트가 `KeyError`로 죽는다.

```python
def _toy_panel():
    counts = {"서울": [100, 150, 200, 250], "부산": [80, 90, 95, 100], "대구": [50, 55, 60, 65]}
    patients = {"서울": [30, 25, 20, 15], "부산": [40, 38, 36, 34], "대구": [45, 44, 43, 42]}
    rows = []
    for sido in ["서울", "부산", "대구"]:
        for i, year in enumerate([2020, 2021, 2022, 2023]):
            rows.append({
                "sido": sido, "year": year,
                "haccp_count": counts[sido][i],
                "haccp_count_prev": counts[sido][i - 1] if i > 0 else None,
                "patients": patients[sido][i],
                "cases": patients[sido][i] // 2,
            })
    return pd.DataFrame(rows)
```

그리고 테스트를 추가한다.

```python
def test_build_design_matrix_lag_uses_previous_year_and_drops_first_year():
    X, y = build_design_matrix(_toy_panel(), lag=1)
    # 시도 3개 x 첫 연도 1개 = 3행이 빠진다
    assert len(X) == len(y) == 9


def test_build_design_matrix_rejects_unsupported_lag():
    with pytest.raises(ValueError):
        build_design_matrix(_toy_panel(), lag=2)


def test_specification_table_lists_all_specifications():
    table = specification_table(_toy_panel())
    assert list(table.columns) == [
        "spec", "coef", "se", "ci_low", "ci_high", "pvalue", "irr", "n"
    ]
    assert len(table) == 5
    assert table["coef"].notna().all()
    # 시차 설정은 첫 연도가 빠지므로 관측치가 더 적어야 한다
    assert table.loc[table["spec"].str.contains("시차"), "n"].iloc[0] == 9
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: FAIL — `TypeError: build_design_matrix() got an unexpected keyword argument 'lag'`

- [ ] **Step 3: 구현**

```python
def build_design_matrix(panel: pd.DataFrame, lag: int = 0):
    df = panel.copy()
    if lag == 0:
        source = df["haccp_count"]
    elif lag == 1:
        source = df["haccp_count_prev"]
    else:
        raise ValueError(f"지원하지 않는 시차: {lag} (0 또는 1만 가능)")
    df["log_haccp_count"] = np.log1p(source)
    df = df[df["log_haccp_count"].notna()]
    sido_dummies = pd.get_dummies(df["sido"], prefix="sido", drop_first=True)
    year_dummies = pd.get_dummies(df["year"], prefix="year", drop_first=True)
    X = pd.concat([df[["log_haccp_count"]], sido_dummies, year_dummies], axis=1).astype(float)
    X.insert(0, "const", 1.0)
    y = df["patients"].astype(float)
    return X, y
```

`lag`를 받는 함수들의 시그니처를 아래와 같이 바꾼다. `_cluster_groups`는 Task 2에서 이미
설계행렬 인덱스를 받도록 만들었으므로 수정이 필요 없다.

```python
def estimate_nb_alpha(panel: pd.DataFrame, lag: int = 0) -> float:
    poisson_result = fit_poisson(panel, lag=lag)
    _, y = build_design_matrix(panel, lag=lag)
    mu = poisson_result.fittedvalues
    numerator = (((y - mu) ** 2 - y) / mu * mu).sum()
    denominator = (mu ** 2).sum()
    return float(numerator / denominator)


def fit_poisson(panel: pd.DataFrame, *, scale=None, cluster: bool = False, lag: int = 0):
    X, y = build_design_matrix(panel, lag=lag)
    return GLM(y, X, family=Poisson()).fit(**_fit_kwargs(panel, X, scale, cluster))


def fit_negative_binomial(panel: pd.DataFrame, alpha: float | None = None,
                          *, cluster: bool = False, lag: int = 0):
    if alpha is None:
        alpha = estimate_nb_alpha(panel, lag=lag)
    X, y = build_design_matrix(panel, lag=lag)
    return GLM(y, X, family=NegativeBinomial(alpha=alpha)).fit(
        **_fit_kwargs(panel, X, None, cluster)
    )
```

그리고 비교표:

```python
def specification_table(panel: pd.DataFrame) -> pd.DataFrame:
    """여러 추론 설정의 결과를 나란히 제시한다.

    기획서 1부의 논지는 "설정에 따라 결론이 흔들린다"이므로 단일 숫자가
    아니라 이 표 전체가 산출물이다.
    """
    specs = [
        ("Poisson (보정 없음)", lambda: fit_poisson(panel)),
        ("Poisson (준포아송)", lambda: fit_poisson(panel, scale="X2")),
        ("Poisson (군집-강건, 시도)", lambda: fit_poisson(panel, cluster=True)),
        ("NegBin (alpha 추정)", lambda: fit_negative_binomial(panel)),
        ("Poisson (준포아송, 1년 시차)", lambda: fit_poisson(panel, scale="X2", lag=1)),
    ]
    rows = []
    for name, fit in specs:
        result = fit()
        summary = association_summary(result)
        rows.append({
            "spec": name,
            "coef": summary["coef"],
            "se": float(result.bse["log_haccp_count"]),
            "ci_low": summary["ci_low"],
            "ci_high": summary["ci_high"],
            "pvalue": summary["pvalue"],
            "irr": summary["irr"],
            "n": int(result.nobs),
        })
    return pd.DataFrame(rows)
```

`scripts/run_stage1.py`의 Stage 1-A 구간을 교체한다. 기존 2행짜리 `stage1a_summary`를
`specification_table(panel)` 결과로 바꾸고 같은 경로
`outputs/report/stage1a_summary.csv`에 저장한다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: 전체 통과. `tests/scripts/test_run_stage1.py`도 깨지지 않아야 한다.

- [ ] **Step 5: 실데이터로 확인**

Run: `.venv/Scripts/python.exe scripts/run_stage1.py`
Expected: `outputs/report/stage1a_summary.csv`에 5개 설정 행이 생성된다. 준포아송 설정의
p값이 약 0.030, 군집-강건 설정이 약 0.035 부근이어야 한다(진단으로 확인된 값).

- [ ] **Step 6: 커밋**

```bash
git add src/analysis/stage1a_did.py scripts/run_stage1.py tests/ outputs/report/stage1a_summary.csv
git commit -m "feat(stage1a): report a specification table instead of a single estimate"
```

---

## Task 4: 회수 사유 위해요소 분류

**Files:**
- Create: `src/preprocessing/hazard_classify.py`
- Test: `tests/preprocessing/test_hazard_classify.py`

**Interfaces:**
- Produces: `classify_hazard(reason) -> str` (반환값은
  `"biological" | "chemical" | "physical" | "labeling" | "other"` 중 하나),
  `HAZARD_LABELS: dict[str, str]` (영문 키 → 한글 표시명),
  `classification_coverage(reasons: pd.Series) -> pd.DataFrame`
  (컬럼: `hazard, n, share`)

**배경:** 회수 사유(`RTRVLPRVNS`)는 고유값이 114개다. HACCP은 생물학적·화학적·물리적
위해요소를 중점관리하는 제도이므로, 이 분류로 묶으면 "인증업체가 어떤 유형의 위해에서
상대적으로 더/덜 회수되는가"를 물을 수 있다.

**분류 규칙은 감사 가능해야 한다.** 키워드 휴리스틱은 오분류를 낳으므로, 분류 결과 중
`other` 비중을 함께 보고해 규칙의 품질을 드러낸다.

**검사 순서가 중요하다.** 물리적(이물)이 가장 명확하므로 먼저, 다음 생물학적(균종명이
구체적), 다음 표시/절차, 다음 화학적(물질명) 순으로 검사한다. `"검출"` 같은 범용 단어는
키워드로 쓰지 않는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/preprocessing/test_hazard_classify.py`를 새로 만든다.

```python
import pandas as pd
from src.preprocessing.hazard_classify import (
    HAZARD_LABELS, classification_coverage, classify_hazard,
)


def test_classifies_physical_hazard():
    assert classify_hazard("금속성이물 기준 규격 부적합") == "physical"


def test_classifies_biological_hazard():
    assert classify_hazard("세균수 기준 규격 부적합") == "biological"
    assert classify_hazard("대장균 기준 규격 부적합") == "biological"


def test_classifies_chemical_hazard():
    assert classify_hazard("잔류농약 기준 초과") == "chemical"
    assert classify_hazard("3-MCPD 기준 규격 초과") == "chemical"


def test_classifies_labeling_violation():
    assert classify_hazard("영업등록을 하지 않고 식품을 제조") == "labeling"
    assert classify_hazard("제조일자 미표시") == "labeling"


def test_unknown_reason_falls_back_to_other():
    assert classify_hazard("도저히 분류할 수 없는 사유") == "other"


def test_null_reason_is_other():
    assert classify_hazard(None) == "other"
    assert classify_hazard(float("nan")) == "other"


def test_physical_checked_before_chemical():
    # "금속"은 중금속(화학적)과 금속성이물(물리적) 양쪽에 나타난다.
    # 이물이 명시되면 물리적이어야 한다.
    assert classify_hazard("금속성이물 검출") == "physical"


def test_every_label_has_korean_name():
    for key in ["biological", "chemical", "physical", "labeling", "other"]:
        assert key in HAZARD_LABELS
        assert HAZARD_LABELS[key]


def test_coverage_reports_share_per_hazard():
    reasons = pd.Series([
        "세균수 기준 규격 부적합",
        "금속성이물 기준 규격 부적합",
        "분류 불가 사유",
        "분류 불가 사유2",
    ])
    cov = classification_coverage(reasons)
    assert list(cov.columns) == ["hazard", "n", "share"]
    assert cov["n"].sum() == 4
    assert cov["share"].sum() == 1.0
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_hazard_classify.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.preprocessing.hazard_classify'`

- [ ] **Step 3: 구현**

```python
"""회수 사유를 HACCP 위해요소 분류 체계로 매핑한다.

HACCP은 생물학적·화학적·물리적 위해요소를 중점관리하는 제도다. 회수 사유를
이 체계로 묶으면 인증업체와 미인증업체가 어떤 유형의 위해에서 갈리는지 물을
수 있다.

검사 순서가 결과를 바꾼다. "금속"은 중금속(화학적)과 금속성이물(물리적) 양쪽에
나타나므로 물리적을 먼저 본다. "검출", "부적합" 같은 범용 단어는 어떤 유형에도
쓰지 않는다 -- 물질명이나 균종명처럼 유형을 특정하는 표현만 키워드로 쓴다.
"""
import math

import pandas as pd

HAZARD_LABELS = {
    "biological": "생물학적",
    "chemical": "화학적",
    "physical": "물리적",
    "labeling": "표시·절차",
    "other": "기타",
}

# 검사 순서대로 나열한다. 앞선 규칙이 우선한다.
_RULES = [
    ("physical", ["이물", "유리조각", "플라스틱조각"]),
    ("biological", [
        "세균", "대장균", "살모넬라", "리스테리아", "황색포도상",
        "클로스트리디움", "바실러스", "진균", "곰팡이", "효모", "미생물",
        "식중독균", "장염비브리오",
    ]),
    ("labeling", [
        "표시", "미표시", "영업등록", "영업신고", "무신고", "무등록",
        "허위", "과대광고", "소분판매",
    ]),
    ("chemical", [
        "농약", "중금속", "카드뮴", "비소", "수은", "아플라톡신",
        "벤조피렌", "MCPD", "산가", "과산화물", "타르색소", "보존료",
        "잔류용매", "이산화황", "방사능", "초산에틸", "파라핀",
        "메탄올", "니코틴", "붕산", "프탈레이트",
    ]),
]


def classify_hazard(reason) -> str:
    if not isinstance(reason, str):
        return "other"
    if isinstance(reason, float) and math.isnan(reason):
        return "other"
    for hazard, keywords in _RULES:
        if any(keyword in reason for keyword in keywords):
            return hazard
    return "other"


def classification_coverage(reasons: pd.Series) -> pd.DataFrame:
    """분류 결과의 유형별 비중. `other` 비중이 규칙 품질의 지표다."""
    hazards = reasons.map(classify_hazard)
    counts = hazards.value_counts()
    return pd.DataFrame({
        "hazard": counts.index,
        "n": counts.to_numpy(),
        "share": (counts / counts.sum()).to_numpy(),
    })
```

`float("nan")`은 `isinstance(reason, str)`에서 이미 걸러지므로 두 번째 검사는 방어적
중복이다. 그대로 둔다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_hazard_classify.py -v`
Expected: PASS

- [ ] **Step 5: 실데이터 분류 품질 확인**

```bash
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0,'.')
import pandas as pd
from src.preprocessing.hazard_classify import classification_coverage
r = pd.read_parquet('data/raw/foodsafety/recalls.parquet')
print(classification_coverage(r['RTRVLPRVNS']).to_string())
"
```

Expected: `other` 비중이 **0.30 이하**여야 한다. 초과하면 규칙이 부족한 것이므로,
미분류 사유 원문을 출력해 키워드를 보강한 뒤 Step 4로 돌아간다. 미분류 목록 확인:

```bash
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0,'.')
import pandas as pd
from src.preprocessing.hazard_classify import classify_hazard
r = pd.read_parquet('data/raw/foodsafety/recalls.parquet')
unc = r[r['RTRVLPRVNS'].map(classify_hazard) == 'other']['RTRVLPRVNS']
print(unc.value_counts().to_string())
"
```

- [ ] **Step 6: 커밋**

```bash
git add src/preprocessing/hazard_classify.py tests/preprocessing/test_hazard_classify.py
git commit -m "feat(preprocessing): map recall reasons onto HACCP hazard categories"
```

---

## Task 5: 인증 후 경과기간 조회

**Files:**
- Modify: `src/preprocessing/company_match.py`
- Test: `tests/preprocessing/test_company_match.py`

**Interfaces:**
- Consumes: `build_haccp_lookup(haccp_df) -> dict[str, list[tuple[int, int]]]` (기존)
- Produces: `years_since_certification(lookup, company_key, year) -> int | None`
  (해당 연도에 유효한 인증 중 가장 최근 발급분 기준 경과 연수. 유효 인증이 없으면 `None`),
  `match_recalls`에 `years_since_cert` 컬럼 추가

**배경:** 주최기관 입장에서 실무적으로 가장 유용한 질문은 "인증받은 지 오래된 업체가
더 위험한가"다. 사후관리 점검 주기 설계에 직결된다.

한 업체가 여러 인증을 보유할 수 있으므로, **회수 연도 기준으로 유효한 인증 중 가장
최근에 발급된 것**을 기준으로 삼는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/preprocessing/test_company_match.py`에 추가한다.

```python
def test_years_since_certification_uses_most_recent_valid_certificate():
    lookup = {"갑": [(2010, 2030), (2020, 2030)]}
    # 2024년 기준 두 인증 모두 유효하지만 최근 발급분은 2020년이다
    assert years_since_certification(lookup, "갑", 2024) == 4


def test_years_since_certification_ignores_expired_certificate():
    lookup = {"갑": [(2010, 2015)]}
    assert years_since_certification(lookup, "갑", 2024) is None


def test_years_since_certification_ignores_future_certificate():
    lookup = {"갑": [(2030, 2040)]}
    assert years_since_certification(lookup, "갑", 2024) is None


def test_years_since_certification_unknown_company_is_none():
    assert years_since_certification({}, "없는업체", 2024) is None


def test_match_recalls_adds_years_since_cert_column():
    haccp_df = pd.DataFrame([
        {"company": "주식회사 갑", "issuedate": "2020-01-01",
         "issueenddate": "2500-12-31"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)갑", "CRET_DTM": "2024-05-01 00:00:00"},
        {"BSSHNM": "없는업체", "CRET_DTM": "2024-05-01 00:00:00"},
    ])
    matched = match_recalls(recall_df, haccp_df)
    assert matched.loc[0, "years_since_cert"] == 4
    assert pd.isna(matched.loc[1, "years_since_cert"])
```

임포트에 `years_since_certification`을 추가한다.

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_company_match.py -v`
Expected: FAIL — `ImportError: cannot import name 'years_since_certification'`

- [ ] **Step 3: 구현**

```python
def years_since_certification(lookup: dict, company_key: str, year: int):
    """해당 연도에 유효한 인증 중 가장 최근 발급분 기준 경과 연수.

    한 업체가 여러 인증을 보유할 수 있으므로, 회수 시점에 유효한 인증들 중
    가장 나중에 발급된 것을 기준으로 삼는다.
    """
    valid = [start for start, end in lookup.get(company_key, []) if start <= year <= end]
    if not valid:
        return None
    return int(year - max(valid))
```

`match_recalls`의 반환 직전에 컬럼을 추가한다.

```python
    df["years_since_cert"] = df.apply(
        lambda r: years_since_certification(lookup, r["_key"], r["recall_year"])
        if pd.notna(r["recall_year"]) and r["_key"] != "" else None,
        axis=1,
    )
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_company_match.py -v`
Expected: PASS

- [ ] **Step 5: 커밋**

```bash
git add src/preprocessing/company_match.py tests/preprocessing/test_company_match.py
git commit -m "feat(preprocessing): expose years elapsed since the governing certification"
```

---

## Task 6: 회수 등급·위해요소 교차분석

**Files:**
- Create: `src/analysis/stage1b_hazard.py`
- Test: `tests/analysis/test_stage1b_hazard.py`

**Interfaces:**
- Consumes: `match_recalls(...)` 출력(컬럼 `haccp_certified_at_recall`,
  `RTRVL_GRDCD_NM`, `RTRVLPRVNS`, `recall_year`, `years_since_cert`),
  `classify_hazard`, `HAZARD_LABELS`
- Produces: `GRADE_ORDER: list[str]`,
  `grade_by_certification(matched) -> pd.DataFrame`,
  `hazard_by_certification(matched) -> pd.DataFrame`,
  `chi_square_test(table) -> dict` (키: `chi2, dof, pvalue, n`)

**배경:** 이것이 기획서 2부의 핵심 근거다. 회수된 업체끼리 비교하므로 **분모가 필요 없고**,
"적발 가능성" 교란도 상당 부분 상쇄된다.

진단으로 확인된 실데이터 패턴(2024년 이후): 1등급 30.9% / 2등급 40.7% / 3등급 50.6%,
chi2 = 7.894, p = 0.0193.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/analysis/test_stage1b_hazard.py`를 새로 만든다.

```python
import pandas as pd
from src.analysis.stage1b_hazard import (
    GRADE_ORDER, chi_square_test, grade_by_certification, hazard_by_certification,
)


def _toy_matched():
    rows = []
    # 1등급은 미인증 위주, 3등급은 인증 위주가 되도록 구성한다
    for grade, n_cert, n_uncert in [("1등급", 2, 8), ("2등급", 5, 5), ("3등급", 8, 2)]:
        for _ in range(n_cert):
            rows.append({"RTRVL_GRDCD_NM": grade, "haccp_certified_at_recall": True,
                         "RTRVLPRVNS": "세균수 기준 규격 부적합", "recall_year": 2025})
        for _ in range(n_uncert):
            rows.append({"RTRVL_GRDCD_NM": grade, "haccp_certified_at_recall": False,
                         "RTRVLPRVNS": "금속성이물 기준 규격 부적합", "recall_year": 2025})
    return pd.DataFrame(rows)


def test_grade_by_certification_returns_ordered_rows_with_rates():
    table = grade_by_certification(_toy_matched())
    assert list(table["grade"]) == GRADE_ORDER
    assert list(table.columns) == ["grade", "uncertified", "certified", "certified_rate"]
    # 1등급 인증 비율 2/10, 3등급 8/10
    assert table.loc[0, "certified_rate"] == 0.2
    assert table.loc[2, "certified_rate"] == 0.8


def test_grade_by_certification_excludes_unknown_grades():
    df = _toy_matched()
    df.loc[len(df)] = {"RTRVL_GRDCD_NM": "", "haccp_certified_at_recall": True,
                       "RTRVLPRVNS": "기타", "recall_year": 2025}
    table = grade_by_certification(df)
    assert table[["uncertified", "certified"]].to_numpy().sum() == 30


def test_hazard_by_certification_uses_korean_labels():
    table = hazard_by_certification(_toy_matched())
    assert set(table["hazard"]) == {"생물학적", "물리적"}
    assert list(table.columns) == ["hazard", "uncertified", "certified", "certified_rate"]


def test_chi_square_test_reports_statistic_and_pvalue():
    table = grade_by_certification(_toy_matched())
    result = chi_square_test(table[["uncertified", "certified"]])
    assert set(result) == {"chi2", "dof", "pvalue", "n"}
    assert result["n"] == 30
    assert result["dof"] == 2
    assert 0.0 <= result["pvalue"] <= 1.0
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_hazard.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.analysis.stage1b_hazard'`

- [ ] **Step 3: 구현**

```python
"""Stage 1-B 심화: 회수된 업체 내부에서 인증업체와 미인증업체를 비교한다.

분모(전체 식품업체 중 인증업체 비율)가 없어도 성립하는 비교다. "인증업체가
회수를 더 당하는가"가 아니라 "회수당할 때 무엇이 다른가"를 묻기 때문이다.
"""
import pandas as pd
from scipy import stats

from src.preprocessing.hazard_classify import HAZARD_LABELS, classify_hazard

GRADE_ORDER = ["1등급", "2등급", "3등급"]


def _crosstab(series: pd.Series, certified: pd.Series, order) -> pd.DataFrame:
    table = pd.crosstab(series, certified.astype(bool))
    for column in (False, True):
        if column not in table.columns:
            table[column] = 0
    table = table.reindex(order).dropna(how="all").fillna(0)
    out = pd.DataFrame({
        "uncertified": table[False].astype(int).to_numpy(),
        "certified": table[True].astype(int).to_numpy(),
    }, index=table.index)
    total = out["uncertified"] + out["certified"]
    out["certified_rate"] = (out["certified"] / total).where(total > 0)
    return out.reset_index()


def grade_by_certification(matched: pd.DataFrame) -> pd.DataFrame:
    df = matched[matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)]
    out = _crosstab(df["RTRVL_GRDCD_NM"], df["haccp_certified_at_recall"], GRADE_ORDER)
    return out.rename(columns={out.columns[0]: "grade"})


def hazard_by_certification(matched: pd.DataFrame) -> pd.DataFrame:
    hazards = matched["RTRVLPRVNS"].map(classify_hazard).map(HAZARD_LABELS)
    order = [HAZARD_LABELS[k] for k in HAZARD_LABELS]
    out = _crosstab(hazards, matched["haccp_certified_at_recall"], order)
    return out.rename(columns={out.columns[0]: "hazard"})


def chi_square_test(table: pd.DataFrame) -> dict:
    chi2, pvalue, dof, _ = stats.chi2_contingency(table.to_numpy())
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "pvalue": float(pvalue),
        "n": int(table.to_numpy().sum()),
    }
```

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_hazard.py -v`
Expected: PASS

- [ ] **Step 5: 실데이터 확인**

```bash
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0,'.')
import pandas as pd
from src.preprocessing.company_match import match_recalls
from src.analysis.stage1b_hazard import grade_by_certification, chi_square_test
h = pd.read_parquet('data/raw/haccp/certifications.parquet')
r = pd.read_parquet('data/raw/foodsafety/recalls.parquet')
m = match_recalls(r, h)
w = m[m['recall_year'] >= 2024]
t = grade_by_certification(w)
print(t.to_string())
print(chi_square_test(t[['uncertified','certified']]))
"
```

Expected: 인증 비율이 등급 순으로 약 0.309 / 0.407 / 0.506, chi2 약 7.894, p 약 0.0193.
크게 다르면 매칭이나 필터가 바뀐 것이므로 원인을 확인한다.

- [ ] **Step 6: 커밋**

```bash
git add src/analysis/stage1b_hazard.py tests/analysis/test_stage1b_hazard.py
git commit -m "feat(stage1b): compare recall severity and hazard type by certification status"
```

---

## Task 7: 순서형 회귀로 교란 통제

**Files:**
- Modify: `src/analysis/stage1b_hazard.py`
- Test: `tests/analysis/test_stage1b_hazard.py`

**Interfaces:**
- Consumes: Task 6의 `GRADE_ORDER`
- Produces: `fit_grade_ordinal(matched, *, control_product_type=True) -> OrderedModel result`,
  `ordinal_summary(result) -> dict` (키: `coef, ci_low, ci_high, pvalue, odds_ratio, n`)

**배경:** Task 6의 교차표만으로는 "인증업체가 다루는 품목이 애초에 덜 위험한 품목이라서"
라는 대립 설명을 배제할 수 없다. 품목유형을 통제한 뒤에도 등급 차이가 남는지 확인해야 한다.

종속변수는 회수 등급(1 → 3, 위해도 감소 방향)이므로 **인증 계수가 양수면 "인증업체일수록
덜 심각한 등급"** 을 뜻한다.

품목유형(`PRDLST_TYPE`)은 범주가 많고 희소하므로 **빈도 10 미만 범주는 `기타`로 통합**한다.

- [ ] **Step 1: 실패하는 테스트 작성**

희소 범주 통합은 별도 단위로 테스트한다. 적합 결과의 계수 이름으로 간접 확인하면, 1~3건
짜리 범주가 특정 등급에 몰려 완전분리(perfect separation)를 일으켜 테스트가 불안정해진다.

```python
def test_group_rare_merges_categories_below_threshold():
    series = pd.Series(["가공식품"] * 12 + ["희귀품목"] * 3)
    grouped = _group_rare(series, minimum=10)
    assert set(grouped) == {"가공식품", "기타"}
    assert (grouped == "기타").sum() == 3


def test_group_rare_keeps_categories_at_threshold():
    series = pd.Series(["가공식품"] * 10 + ["축산물"] * 10)
    grouped = _group_rare(series, minimum=10)
    assert set(grouped) == {"가공식품", "축산물"}


def test_fit_grade_ordinal_returns_certification_coefficient():
    df = _toy_matched()
    df["PRDLST_TYPE"] = "가공식품"
    result = fit_grade_ordinal(df, control_product_type=False)
    summary = ordinal_summary(result)
    assert set(summary) == {"coef", "ci_low", "ci_high", "pvalue", "odds_ratio", "n"}
    assert summary["n"] == 30
    # 토이 데이터는 인증일수록 등급 숫자가 커지도록(=덜 심각) 구성했다
    assert summary["coef"] > 0
    assert summary["odds_ratio"] > 1


def test_fit_grade_ordinal_runs_with_product_type_control():
    df = _toy_matched()
    # 등급·인증여부와 교락되지 않도록 번갈아 배정한다. 블록으로 배정하면
    # 품목이 등급과 거의 일치해버려 적합이 불안정해진다.
    df["PRDLST_TYPE"] = ["가공식품", "축산물"] * 15
    summary = ordinal_summary(fit_grade_ordinal(df, control_product_type=True))
    assert np.isfinite(summary["coef"])
    assert summary["n"] == 30
```

임포트에 `_group_rare`와 `import numpy as np`를 추가한다.

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_hazard.py -v`
Expected: FAIL — `ImportError: cannot import name 'fit_grade_ordinal'`

- [ ] **Step 3: 구현**

`statsmodels.api`를 쓰지 않고 `OrderedModel`만 직접 임포트한다.

```python
from statsmodels.miscmodels.ordinal_model import OrderedModel

RARE_PRODUCT_TYPE_MIN = 10


def _group_rare(series: pd.Series, minimum: int = RARE_PRODUCT_TYPE_MIN) -> pd.Series:
    counts = series.value_counts()
    keep = set(counts[counts >= minimum].index)
    return series.where(series.isin(keep), "기타")


def fit_grade_ordinal(matched: pd.DataFrame, *, control_product_type: bool = True):
    """회수 등급을 순서형 종속변수로 두고 인증 여부의 효과를 추정한다.

    등급은 1등급(가장 위해)에서 3등급(경미) 방향이므로, 인증 계수가 양수이면
    "인증업체의 회수가 덜 심각한 등급에 몰린다"는 뜻이다.
    """
    df = matched[matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)].copy()
    y = pd.Categorical(df["RTRVL_GRDCD_NM"], categories=GRADE_ORDER, ordered=True)
    X = pd.DataFrame(
        {"certified": df["haccp_certified_at_recall"].astype(bool).astype(float)},
        index=df.index,
    )
    if control_product_type and "PRDLST_TYPE" in df.columns:
        grouped = _group_rare(df["PRDLST_TYPE"].fillna("기타"))
        dummies = pd.get_dummies(grouped, prefix="type", drop_first=True).astype(float)
        X = pd.concat([X, dummies], axis=1)
    return OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False)


def ordinal_summary(result) -> dict:
    coef = float(result.params["certified"])
    ci_low, ci_high = result.conf_int().loc["certified"]
    return {
        "coef": coef,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pvalue": float(result.pvalues["certified"]),
        "odds_ratio": float(np.exp(coef)),
        "n": int(result.nobs),
    }
```

`import numpy as np`를 `stage1b_hazard.py` 파일 상단에 추가한다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_hazard.py -v`
Expected: PASS. 수렴 경고가 뜨면 결함으로 보고한다.

- [ ] **Step 5: 실데이터 확인**

```bash
.venv/Scripts/python.exe -c "
import sys; sys.path.insert(0,'.')
import pandas as pd
from src.preprocessing.company_match import match_recalls
from src.analysis.stage1b_hazard import fit_grade_ordinal, ordinal_summary
h = pd.read_parquet('data/raw/haccp/certifications.parquet')
r = pd.read_parquet('data/raw/foodsafety/recalls.parquet')
w = match_recalls(r, h)
w = w[w['recall_year'] >= 2024]
for ctrl in (False, True):
    print('품목통제=', ctrl, ordinal_summary(fit_grade_ordinal(w, control_product_type=ctrl)))
"
```

Expected: 통제 전후 모두 `coef`가 양수. 품목 통제 후 계수가 크게 줄거나 부호가 바뀌면
**그 자체가 중요한 발견**이므로 보고서에 반드시 기록한다(교란이 설명의 상당 부분이라는 뜻).

- [ ] **Step 6: 커밋**

```bash
git add src/analysis/stage1b_hazard.py tests/analysis/test_stage1b_hazard.py
git commit -m "feat(stage1b): control for product type with an ordinal model of recall grade"
```

---

## Task 8: 산출물 통합

**Files:**
- Modify: `src/analysis/stage1b_hazard.py`
- Modify: `scripts/run_stage1.py`
- Modify: `src/visualization/plots.py`
- Test: `tests/analysis/test_stage1b_hazard.py`, `tests/visualization/test_plots.py`,
  `tests/scripts/test_run_stage1.py`

**Interfaces:**
- Consumes: Task 3·6·7의 모든 산출 함수
- Produces: `deep_dive_report(matched) -> dict` (키: `grade_table, hazard_table,
  grade_chi2, hazard_chi2, ordinal_raw, ordinal_controlled, tenure`),
  `save_deep_dive(report, out_dir)`,
  `plot_grade_by_certification(grade_table, out_path)`

**배경:** 기획서에 넣을 표와 그림을 파일로 떨어뜨린다. 그림은 `plots.py`의 기존 규약
(Agg 백엔드, Malgun Gothic)을 따른다.

`tenure`는 인증 후 경과기간별 회수 등급 분포다(Task 5의 `years_since_cert` 사용).
표본이 작으므로 구간(0-2년 / 3-5년 / 6년+)으로 묶는다.

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/analysis/test_stage1b_hazard.py`에 추가한다.

```python
def test_deep_dive_report_contains_all_sections(tmp_path):
    df = _toy_matched()
    df["PRDLST_TYPE"] = "가공식품"
    # 경과기간은 인증업체에만 존재한다. 미인증 행은 None이어야 하고
    # tenure 집계에서 빠져야 한다.
    df["years_since_cert"] = df["haccp_certified_at_recall"].map({True: 3.0, False: None})
    report = deep_dive_report(df)
    assert report["tenure"]["n"].sum() == 15
    assert set(report) == {
        "grade_table", "hazard_table", "grade_chi2", "hazard_chi2",
        "ordinal_raw", "ordinal_controlled", "tenure",
    }
    save_deep_dive(report, str(tmp_path))
    assert (tmp_path / "stage1b_grade_by_cert.csv").exists()
    assert (tmp_path / "stage1b_hazard_by_cert.csv").exists()
    assert (tmp_path / "stage1b_tests.csv").exists()
    assert (tmp_path / "stage1b_tenure.csv").exists()
```

`tests/visualization/test_plots.py`에 추가한다.

```python
def test_plot_grade_by_certification_creates_file(tmp_path):
    from src.visualization.plots import plot_grade_by_certification
    table = pd.DataFrame({
        "grade": ["1등급", "2등급", "3등급"],
        "uncertified": [47, 35, 80],
        "certified": [21, 24, 82],
        "certified_rate": [0.309, 0.407, 0.506],
    })
    out_path = tmp_path / "fig4_grade_by_cert.png"
    plot_grade_by_certification(table, str(out_path))
    assert out_path.exists()
    assert out_path.stat().st_size > 0
```

`tests/scripts/test_run_stage1.py`는 **픽스처를 반드시 확장해야 한다.** 현재 회수 픽스처는
`BSSHNM`과 `CRET_DTM` 두 컬럼에 1행뿐이라, 신규 분석이 요구하는 `RTRVL_GRDCD_NM`,
`PRDLST_TYPE`, `RTRVLPRVNS`가 없어 `KeyError`로 죽는다. 또 순서형 모형이 적합되려면
등급이 3개 다 있고 인증/미인증이 섞여 있어야 한다.

`haccp_df`는 그대로 두고(`(주)도야지식품` 1개 업체), `recall_df`를 아래로 교체한다.
`(주)도야지식품`은 매칭되어 인증으로, `무인증업체`는 미인증으로 잡힌다. 등급이 올라갈수록
인증 비율이 높아지도록 구성해 완전분리를 피한다.

회수 사유는 **두 유형 이상**이어야 한다. 한 종류뿐이면 위해요소 분할표가 1행이 되어
`chi2_contingency`가 예외를 낸다(실데이터는 유형이 5개라 생기지 않는 상황이므로, 제품
코드에 방어 로직을 넣지 말고 픽스처를 고친다).

```python
    reasons = ["세균수 기준 규격 부적합", "금속성이물 기준 규격 부적합"]
    recall_rows = []
    for grade, n_cert, n_uncert in [("1등급", 1, 3), ("2등급", 2, 2), ("3등급", 3, 1)]:
        for _ in range(n_cert):
            recall_rows.append({"BSSHNM": "(주)도야지식품", "RTRVL_GRDCD_NM": grade})
        for _ in range(n_uncert):
            recall_rows.append({"BSSHNM": "무인증업체", "RTRVL_GRDCD_NM": grade})
    recall_df = pd.DataFrame([
        {**row, "CRET_DTM": "2025-01-01 00:00:00", "PRDLST_TYPE": "가공식품",
         "RTRVLPRVNS": reasons[i % 2]}
        for i, row in enumerate(recall_rows)
    ])
```

단언에 신규 산출물을 추가한다.

```python
    assert (tmp_path / "outputs" / "report" / "stage1b_grade_by_cert.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_hazard_by_cert.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_tests.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_tenure.csv").exists()
    assert (tmp_path / "outputs" / "figures" / "fig4_grade_by_cert.png").exists()
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: FAIL — `ImportError: cannot import name 'deep_dive_report'`

- [ ] **Step 3: 구현**

`src/analysis/stage1b_hazard.py`에 추가한다.

```python
TENURE_BINS = [-0.01, 2, 5, 1000]
TENURE_LABELS = ["0-2년", "3-5년", "6년 이상"]


def _tenure_table(matched: pd.DataFrame) -> pd.DataFrame:
    df = matched[
        matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)
        & matched["years_since_cert"].notna()
    ].copy()
    if df.empty:
        return pd.DataFrame(columns=["tenure", "n", "mean_grade"])
    df["tenure"] = pd.cut(df["years_since_cert"], bins=TENURE_BINS, labels=TENURE_LABELS)
    df["grade_num"] = df["RTRVL_GRDCD_NM"].map({g: i + 1 for i, g in enumerate(GRADE_ORDER)})
    grouped = df.groupby("tenure", observed=False)["grade_num"]
    return pd.DataFrame({
        "tenure": TENURE_LABELS,
        "n": grouped.count().reindex(TENURE_LABELS).fillna(0).astype(int).to_numpy(),
        "mean_grade": grouped.mean().reindex(TENURE_LABELS).to_numpy(),
    })


def deep_dive_report(matched: pd.DataFrame) -> dict:
    grade_table = grade_by_certification(matched)
    hazard_table = hazard_by_certification(matched)
    return {
        "grade_table": grade_table,
        "hazard_table": hazard_table,
        "grade_chi2": chi_square_test(grade_table[["uncertified", "certified"]]),
        "hazard_chi2": chi_square_test(hazard_table[["uncertified", "certified"]]),
        "ordinal_raw": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=False)),
        "ordinal_controlled": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=True)),
        "tenure": _tenure_table(matched),
    }


def save_deep_dive(report: dict, out_dir: str = "outputs/report") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report["grade_table"].to_csv(out / "stage1b_grade_by_cert.csv", index=False)
    report["hazard_table"].to_csv(out / "stage1b_hazard_by_cert.csv", index=False)
    report["tenure"].to_csv(out / "stage1b_tenure.csv", index=False)
    pd.DataFrame([
        {"test": "grade_chi2", **report["grade_chi2"]},
        {"test": "hazard_chi2", **report["hazard_chi2"]},
        {"test": "ordinal_raw", **report["ordinal_raw"]},
        {"test": "ordinal_controlled", **report["ordinal_controlled"]},
    ]).to_csv(out / "stage1b_tests.csv", index=False)
```

`from pathlib import Path`를 파일 상단에 추가한다.

`src/visualization/plots.py`에 추가한다.

```python
def plot_grade_by_certification(grade_table: pd.DataFrame, out_path: str) -> None:
    """회수 등급별 HACCP 인증업체 비율. 등급은 1등급(위해 큼)에서
    3등급(경미) 순이므로, 오른쪽으로 갈수록 비율이 높아지면 인증업체의
    회수가 덜 심각한 쪽에 몰린다는 뜻이다."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(grade_table["grade"], grade_table["certified_rate"] * 100)
    ax.set_xlabel("회수 등급 (1등급: 위해 가장 큼)")
    ax.set_ylabel("HACCP 인증업체 비율 (%)")
    ax.set_title("회수 등급별 HACCP 인증업체 비율")
    for x, rate, n_unc, n_cert in zip(
        grade_table["grade"], grade_table["certified_rate"],
        grade_table["uncertified"], grade_table["certified"],
    ):
        ax.text(x, rate * 100 + 1, f"{rate * 100:.1f}%\n(n={n_unc + n_cert})",
                ha="center", va="bottom")
    ax.set_ylim(0, 100)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
```

`scripts/run_stage1.py`의 Stage 1-B 구간 뒤에 추가한다.

```python
    print("[4/5] Stage 1-B 심화: 등급·위해요소 교차분석...")
    window = matched[matched["recall_year"] >= WINDOW_START_YEAR]
    deep = deep_dive_report(window)
    save_deep_dive(deep)
    plot_grade_by_certification(deep["grade_table"],
                                "outputs/figures/fig4_grade_by_cert.png")
    print(deep["grade_table"].to_string())
    print("등급 카이제곱:", deep["grade_chi2"])
    print("순서형(품목통제):", deep["ordinal_controlled"])
```

임포트와 진행 표시([n/5])를 맞춰 조정한다. `WINDOW_START_YEAR`는
`src.analysis.stage1b_representation`에서 가져온다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: 전체 통과, 출력 깨끗

- [ ] **Step 5: 실데이터 전체 실행**

Run: `.venv/Scripts/python.exe scripts/run_stage1.py`
Expected: `outputs/report/`에 `stage1a_summary.csv`, `stage1b_summary.csv`,
`stage1b_grade_by_cert.csv`, `stage1b_hazard_by_cert.csv`, `stage1b_tests.csv`,
`stage1b_tenure.csv`가 생성되고 `outputs/figures/`에 그림 2개가 생성된다.
그림의 한글이 깨지지 않았는지 이미지를 직접 열어 확인한다.

- [ ] **Step 6: 커밋**

```bash
git add src/ scripts/ tests/ outputs/report/
git commit -m "feat(stage1b): assemble deep-dive tables, tests, and severity figure"
```

---

## 실행 후 할 일 (이 계획의 범위 밖)

1. `devlog/10.회수데이터-심화결과.md` 작성 — 실제 수치와 해석
2. 기획서 2단 구성에 맞춘 초안 문구 작성
3. 분모 데이터(localdata) 확보 여부에 따라 44.1%의 의미 부여 재검토
