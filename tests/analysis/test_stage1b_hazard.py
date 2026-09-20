import numpy as np
import pandas as pd
import pytest
from src.analysis.stage1b_hazard import (
    GRADE_ORDER, _crosstab, _group_rare, chi_square_test, deep_dive_report,
    fit_grade_ordinal, grade_by_certification, hazard_by_certification,
    hazard_chi2_biological_vs_rest, hazard_chi2_genuine_classes, ordinal_summary,
    save_deep_dive,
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
    df["years_since_latest_cert"] = df["haccp_certified_at_recall"].map({True: 3.0, False: None})
    report = deep_dive_report(df)
    assert report["tenure"]["n"].sum() == 15
    assert set(report) == {
        "grade_table", "hazard_table", "hazard_coverage", "grade_chi2", "hazard_chi2",
        "hazard_chi2_genuine_classes", "hazard_chi2_biological_vs_rest",
        "ordinal_raw", "ordinal_controlled", "tenure",
    }
    save_deep_dive(report, str(tmp_path))
    assert (tmp_path / "stage1b_grade_by_cert.csv").exists()
    assert (tmp_path / "stage1b_hazard_by_cert.csv").exists()
    assert (tmp_path / "stage1b_tests.csv").exists()
    assert (tmp_path / "stage1b_tenure.csv").exists()
    assert (tmp_path / "stage1b_hazard_coverage.csv").exists()


def test_deep_dive_report_raises_on_missing_certification_column():
    # deep_dive_report는 company_match.match_recalls()가 생성하는
    # haccp_certified_at_recall 열을 요구한다. 이 열 없이 넘기는 실수(예: 원본
    # 회수 DataFrame을 그대로 넘김)는 알아보기 쉬운 오류로 즉시 실패해야 한다.
    df = pd.DataFrame({"RTRVL_GRDCD_NM": ["1등급"], "RTRVLPRVNS": ["세균 검출"]})
    with pytest.raises(ValueError, match="haccp_certified_at_recall"):
        deep_dive_report(df)


def test_hazard_chi2_genuine_classes_excludes_labeling_and_other():
    table = hazard_by_certification(_toy_matched())
    result = hazard_chi2_genuine_classes(table)
    # 토이 데이터는 생물학적/물리적만 갖고 있으므로 그대로 재현되어야 한다
    expected = chi_square_test(table[["uncertified", "certified"]])
    assert result == expected


def test_hazard_chi2_biological_vs_rest_collapses_to_2x2():
    table = hazard_by_certification(_toy_matched())
    result = hazard_chi2_biological_vs_rest(table)
    assert result["dof"] == 1
    # 손으로 계산: 생물학적(비인증0/인증15) vs 물리적(비인증15/인증0)
    bio_row = table[table["hazard"] == "생물학적"][["uncertified", "certified"]].iloc[0]
    assert bio_row["uncertified"] == 0
    assert bio_row["certified"] == 15


def test_crosstab_certified_rate_matches_hand_computed_fraction():
    # order에 없는 범주(C)는 pd.crosstab이 애초에 관측하지 못해 reindex 후
    # 전부 NaN이 되고 dropna(how="all")로 걸러진다는 걸 함께 문서화한다 --
    # .where(total > 0)이 실제로 NaN을 만들어내는 입력은 현재 공개
    # 인터페이스로는 구성할 수 없으므로, 대신 실제 도달하는 total>0 경로의
    # 산술이 맞는지 손계산과 대조한다.
    series = pd.Series(["A", "A", "B", "B", "B"])
    certified = pd.Series([True, False, True, True, False])
    out = _crosstab(series, certified, order=["A", "B", "C"])
    assert "C" not in out[out.columns[0]].to_numpy()
    row_a = out[out[out.columns[0]] == "A"].iloc[0]
    row_b = out[out[out.columns[0]] == "B"].iloc[0]
    # A: uncertified 1, certified 1 -> 1/2. B: uncertified 1, certified 2 -> 2/3.
    assert row_a["certified_rate"] == pytest.approx(0.5)
    assert row_b["certified_rate"] == pytest.approx(2 / 3)


def test_chi_square_test_matches_hand_computed_statistic():
    # 2x2 완전 분리 표 [[10, 0], [0, 10]]: 기대빈도는 각 셀 5.0, scipy 기본값인
    # 예이츠 연속성 보정을 적용하면 카이제곱 = sum((|O-E|-0.5)^2 / E)
    # = 4 * (4.5^2 / 5) = 16.2 로 손으로 계산된다.
    table = pd.DataFrame({"uncertified": [10, 0], "certified": [0, 10]})
    result = chi_square_test(table)
    assert result["chi2"] == pytest.approx(16.2)
    assert result["dof"] == 1
    assert result["n"] == 20
