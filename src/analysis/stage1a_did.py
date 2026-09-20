"""Stage 1-A: 시도x연도 패널 Poisson/NegBin 연관성 분석.

statsmodels.api 를 통째로 임포트하지 않는다 (Global Constraints 참고) —
필요한 GLM 서브모듈만 직접 임포트한다.

설계 변경 이력 (2026-09-19, 실데이터 투입 후 발견):
당초 "전년대비 인증업체수 5% 이상 증가 = 처치"라는 이분형 treated 플래그로
DiD를 시도했으나, 실제 데이터에서는 2011~2025년의 모든 시도x연도 조합이
예외 없이 이 기준을 충족해(성장률 최솟값 5.8%) treated가 사실상 "2010년
여부"와 동일해지고, 연도 고정효과와 완전 선형종속되어 설계행렬이
rank-deficient해지는 문제가 발생했다. HACCP 인증은 전국적으로 꾸준히
증가하는 자발적 제도라 이분형 "처치" 개념 자체가 실제 데이터의 지역간
정책 차이를 포착하지 못한다는 판단 하에, 이분형 treated 대신 연속형
log(haccp_count)를 설명변수로 쓰는 연관성(association) 분석으로 전환한다.
계수는 인과적 "처치 효과"가 아니라 "인증업체 밀도와 식중독 발생의 연관성"
으로 해석해야 한다.
"""
import numpy as np
import pandas as pd
from statsmodels.genmod.families import NegativeBinomial, Poisson
from statsmodels.genmod.generalized_linear_model import GLM


def build_design_matrix(panel: pd.DataFrame, lag: int = 0):
    df = panel.copy()
    # log1p: 인증업체수가 0인 시도x연도 셀에서도 -inf가 발생하지 않도록 한다
    # (실데이터에서는 최솟값이 8이라 영향이 미미하지만, 방어적으로 사용).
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


def fit_poisson(panel: pd.DataFrame, *, scale=None, cluster: bool = False, lag: int = 0):
    X, y = build_design_matrix(panel, lag=lag)
    return GLM(y, X, family=Poisson()).fit(**_fit_kwargs(panel, X, scale, cluster))


def estimate_nb_alpha(panel: pd.DataFrame, lag: int = 0) -> float:
    """Cameron-Trivedi NB2 보조회귀로 음이항 분산모수를 추정한다.

    statsmodels의 GLM NegativeBinomial 족은 alpha를 추정하지 않고 기본값
    1.0을 쓴다. 실데이터에서 이 값은 크게 과대설정되어 신뢰구간을 부풀린다.

    Raises:
        ValueError: 데이터가 Poisson 모형 대비 과소산포(underdispersed)인 경우.
        이는 NB2 모형이 적절하지 않음을 의미한다.
    """
    poisson_result = fit_poisson(panel, lag=lag)
    _, y = build_design_matrix(panel, lag=lag)
    mu = poisson_result.fittedvalues
    numerator = (((y - mu) ** 2 - y) / mu * mu).sum()
    denominator = (mu ** 2).sum()
    alpha = float(numerator / denominator)
    if alpha <= 0:
        raise ValueError(
            "Data is underdispersed relative to Poisson model (alpha <= 0). "
            "The negative binomial NB2 dispersion parameter is not identified. "
            "Poisson model or a different distributional assumption may be more appropriate."
        )
    return alpha


def fit_negative_binomial(panel: pd.DataFrame, alpha: float | None = None,
                          *, cluster: bool = False, lag: int = 0):
    if alpha is None:
        alpha = estimate_nb_alpha(panel, lag=lag)
    X, y = build_design_matrix(panel, lag=lag)
    return GLM(y, X, family=NegativeBinomial(alpha=alpha)).fit(
        **_fit_kwargs(panel, X, None, cluster)
    )


def association_summary(result) -> dict:
    coef = result.params["log_haccp_count"]
    ci_low, ci_high = result.conf_int().loc["log_haccp_count"]
    return {
        "coef": float(coef),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pvalue": float(result.pvalues["log_haccp_count"]),
        "irr": float(np.exp(coef)),
    }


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
