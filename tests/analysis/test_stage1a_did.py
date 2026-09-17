import numpy as np
import pandas as pd
from src.analysis.stage1a_did import (
    add_treatment_flag, build_design_matrix, fit_negative_binomial, fit_poisson,
    treatment_effect_summary,
)


def _toy_panel():
    rows = []
    for sido in ["서울", "부산", "대구"]:
        for year in [2020, 2021, 2022, 2023]:
            growth = 0.10 if (sido == "서울" and year >= 2022) else 0.01
            patients = 5 if (sido == "서울" and year >= 2022) else 20
            rows.append({"sido": sido, "year": year, "haccp_growth_rate": growth,
                         "patients": patients, "cases": patients // 2})
    return pd.DataFrame(rows)


def test_add_treatment_flag_marks_high_growth_rows():
    flagged = add_treatment_flag(_toy_panel(), threshold=0.05)
    seoul_2022 = flagged[(flagged.sido == "서울") & (flagged.year == 2022)].iloc[0]
    assert seoul_2022["treated"] == 1
    busan_2022 = flagged[(flagged.sido == "부산") & (flagged.year == 2022)].iloc[0]
    assert busan_2022["treated"] == 0


def test_add_treatment_flag_treats_missing_growth_as_untreated():
    panel = _toy_panel()
    panel.loc[0, "haccp_growth_rate"] = None
    flagged = add_treatment_flag(panel)
    assert flagged.loc[0, "treated"] == 0


def test_build_design_matrix_has_expected_columns():
    X, y = build_design_matrix(_toy_panel())
    assert "const" in X.columns
    assert "treated" in X.columns
    assert any(c.startswith("sido_") for c in X.columns)
    assert any(c.startswith("year_") for c in X.columns)
    assert len(y) == len(X) == 12


def test_fit_poisson_returns_treated_coefficient_and_summary():
    result = fit_poisson(_toy_panel())
    assert "treated" in result.params.index
    summary = treatment_effect_summary(result)
    assert set(summary.keys()) == {"coef", "ci_low", "ci_high", "pvalue", "irr"}
    assert np.isfinite(summary["coef"])
    assert summary["irr"] > 0


def test_fit_negative_binomial_returns_treated_coefficient_and_summary():
    result = fit_negative_binomial(_toy_panel())
    assert "treated" in result.params.index
    summary = treatment_effect_summary(result)
    assert set(summary.keys()) == {"coef", "ci_low", "ci_high", "pvalue", "irr"}
    assert np.isfinite(summary["coef"])
    assert summary["irr"] > 0
