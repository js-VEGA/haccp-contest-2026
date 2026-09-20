import numpy as np
import pandas as pd
import pytest
from src.analysis.stage1a_did import (
    association_summary, build_design_matrix, estimate_nb_alpha, fit_negative_binomial, fit_poisson,
    specification_table,
)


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


def _overdispersed_panel():
    # Data generated from negative_binomial distribution (numpy seed=42)
    # with high variance relative to mean, indicating true overdispersion.
    # Cameron-Trivedi estimate for this data: alpha=0.029423
    counts = {"서울": [104, 107, 78, 63], "부산": [85, 64, 149, 89], "대구": [124, 102, 126, 120]}
    patients = {"서울": [102, 156, 169, 92], "부산": [192, 144, 114, 105], "대구": [92, 140, 172, 133]}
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


def test_build_design_matrix_has_expected_columns():
    X, y = build_design_matrix(_toy_panel())
    assert "const" in X.columns
    assert "log_haccp_count" in X.columns
    assert any(c.startswith("sido_") for c in X.columns)
    assert any(c.startswith("year_") for c in X.columns)
    assert len(y) == len(X) == 12


def test_build_design_matrix_is_full_rank():
    # 회귀분석에 쓸 실제 설명변수가 연도/시도 고정효과와 선형종속이면
    # 추정이 수치적으로 붕괴한다(실데이터에서 발견된 문제의 회귀 방지 테스트).
    X, _ = build_design_matrix(_toy_panel())
    rank = np.linalg.matrix_rank(X.to_numpy())
    assert rank == X.shape[1]


def test_fit_poisson_returns_log_haccp_coefficient_and_summary():
    result = fit_poisson(_toy_panel())
    assert "log_haccp_count" in result.params.index
    summary = association_summary(result)
    assert set(summary.keys()) == {"coef", "ci_low", "ci_high", "pvalue", "irr"}
    assert np.isfinite(summary["coef"])
    assert summary["irr"] > 0


def test_fit_negative_binomial_returns_log_haccp_coefficient_and_summary():
    # Use explicit alpha since _toy_panel() is underdispersed and would raise ValueError
    result = fit_negative_binomial(_toy_panel(), alpha=0.5)
    assert "log_haccp_count" in result.params.index
    summary = association_summary(result)
    assert set(summary.keys()) == {"coef", "ci_low", "ci_high", "pvalue", "irr"}
    assert np.isfinite(summary["coef"])
    assert summary["irr"] > 0


def test_estimate_nb_alpha_returns_positive_finite_value():
    alpha = estimate_nb_alpha(_overdispersed_panel())
    assert np.isfinite(alpha)
    assert alpha > 0


def test_fit_negative_binomial_uses_estimated_alpha_by_default():
    # alpha를 명시하지 않으면 추정값을 쓰므로, alpha=1.0을 강제한 적합과
    # 결과가 달라야 한다. 같다면 추정이 무시되고 있다는 뜻이다.
    panel = _overdispersed_panel()
    auto = fit_negative_binomial(panel)
    forced = fit_negative_binomial(panel, alpha=1.0)
    assert auto.bse["log_haccp_count"] != forced.bse["log_haccp_count"]


def test_fit_negative_binomial_respects_explicit_alpha():
    panel = _toy_panel()
    a = fit_negative_binomial(panel, alpha=0.5)
    b = fit_negative_binomial(panel, alpha=0.5)
    assert a.bse["log_haccp_count"] == b.bse["log_haccp_count"]


def test_estimate_nb_alpha_raises_on_underdispersed_data():
    # _toy_panel() is underdispersed (raw Cameron-Trivedi estimate: -0.0262).
    # The function must raise ValueError, not silently clamp to 1e-6.
    with pytest.raises(ValueError, match="underdispersed"):
        estimate_nb_alpha(_toy_panel())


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
    # cluster=True가 조용히 무시돼도 SE는 유한하므로, 유한성만 확인하는
    # 검사로는 무시된 채로 통과할 수 있다(C1이 이 결과를 spec 테이블에
    # 새로 얹으므로 이 회귀를 반드시 잡아야 한다). Poisson 쪽 테스트처럼
    # 군집 SE가 비군집 SE와 실제로 달라지는지까지 확인한다.
    panel = _overdispersed_panel()
    naive = fit_negative_binomial(panel)
    clustered = fit_negative_binomial(panel, cluster=True)
    assert np.isfinite(clustered.bse["log_haccp_count"])
    assert clustered.params["log_haccp_count"] == pytest.approx(
        naive.params["log_haccp_count"]
    )
    assert clustered.bse["log_haccp_count"] != naive.bse["log_haccp_count"]


def test_fit_negative_binomial_accepts_lag_and_cluster_together():
    # C1이 specification_table에 추가하는 "NegBin (alpha 추정 + 군집-강건)"
    # 행은 lag=1과 결합될 수 있는 경로이므로(스펙 테이블은 아직 이 조합을
    # 쓰지 않지만 fit_negative_binomial의 공개 계약상 도달 가능하다) 최소한
    # 적합에 성공하고 유한한 계수를 내는지 확인한다.
    panel = _overdispersed_panel()
    result = fit_negative_binomial(panel, cluster=True, lag=1)
    assert np.isfinite(result.params["log_haccp_count"])
    assert np.isfinite(result.bse["log_haccp_count"])


def test_build_design_matrix_lag_uses_previous_year_and_drops_first_year():
    X, y = build_design_matrix(_toy_panel(), lag=1)
    # 시도 3개 x 첫 연도 1개 = 3행이 빠진다
    assert len(X) == len(y) == 9


def test_build_design_matrix_rejects_unsupported_lag():
    with pytest.raises(ValueError):
        build_design_matrix(_toy_panel(), lag=2)


def test_specification_table_lists_all_specifications():
    # _toy_panel() is underdispersed and would make the NegBin (alpha 추정)
    # specification raise ValueError, so this uses _overdispersed_panel()
    # instead. It has the same 3 sido x 4 year shape, so the lag
    # specification's expected n == 9 still holds.
    table = specification_table(_overdispersed_panel())
    assert list(table.columns) == [
        "spec", "coef", "se", "ci_low", "ci_high", "pvalue", "irr", "n", "n_clusters"
    ]
    # 정확한 이름과 순서를 고정한다: 순서가 바뀌거나 잘못된 scale 인자로
    # 대체되는 회귀를 잡기 위함이다.
    assert list(table["spec"]) == [
        "Poisson (보정 없음)",
        "Poisson (준포아송)",
        "Poisson (군집-강건, 시도)",
        "NegBin (alpha 추정)",
        "NegBin (alpha 추정 + 군집-강건)",
        "Poisson (준포아송, 1년 시차)",
    ]
    assert len(table) == 6
    assert table["coef"].notna().all()
    # 시차 설정은 첫 연도가 빠지므로 관측치가 더 적어야 한다
    assert table.loc[table["spec"].str.contains("시차"), "n"].iloc[0] == 9
    # 군집-강건 설정에는 군집 수(16개 시도 상당, 토이 데이터에서는 3개)가
    # 채워지고, 나머지 행은 pandas NA여야 한다(0도 빈 문자열도 아니다).
    clustered = table[table["spec"].str.contains("군집")]
    assert clustered["n_clusters"].notna().all()
    assert (clustered["n_clusters"] == 3).all()
    unclustered = table[~table["spec"].str.contains("군집")]
    assert unclustered["n_clusters"].isna().all()
