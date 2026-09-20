import numpy as np
import pandas as pd
from src.analysis.stage1b_hazard import (
    GRADE_ORDER, _group_rare, chi_square_test, deep_dive_report, fit_grade_ordinal,
    grade_by_certification, hazard_by_certification, ordinal_summary, save_deep_dive,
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
