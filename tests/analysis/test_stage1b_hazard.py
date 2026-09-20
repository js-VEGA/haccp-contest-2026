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
