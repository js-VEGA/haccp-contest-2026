import pandas as pd
from src.preprocessing.build_panel import (
    _haccp_active_counts, _food_poisoning_counts, build_panel, YEAR_START, YEAR_END,
)


def test_haccp_active_counts_dedups_company_within_validity_window():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-01-01", "issueenddate": "2018-01-01"},
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-06-01", "issueenddate": "2018-06-01"},
        {"area1": "서울특별시", "company": "B사", "issuedate": "2020-01-01", "issueenddate": "2023-01-01"},
    ])
    counts = _haccp_active_counts(haccp_df)
    row_2016 = counts[(counts.sido == "서울") & (counts.year == 2016)].iloc[0]
    assert row_2016["haccp_count"] == 1
    row_2021 = counts[(counts.sido == "서울") & (counts.year == 2021)].iloc[0]
    assert row_2021["haccp_count"] == 1
    row_2010 = counts[(counts.sido == "서울") & (counts.year == 2010)].iloc[0]
    assert row_2010["haccp_count"] == 0


def test_haccp_active_counts_treats_2500_sentinel_as_open_ended():
    """실제 HACCP API는 만료없음을 issueenddate="2500-12-31" 로 표현한다.
    pandas Timestamp 상한(2262-04-11)에 걸려 NaT 로 유실되지 않아야 한다."""
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": "A사", "issuedate": "2020-01-01", "issueenddate": "2500-12-31"},
    ])
    counts = _haccp_active_counts(haccp_df)
    row_2024 = counts[(counts.sido == "서울") & (counts.year == 2024)].iloc[0]
    assert row_2024["haccp_count"] == 1


def test_food_poisoning_counts_fills_zero_for_missing_combos():
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    counts = _food_poisoning_counts(fp_df)
    seoul_2020 = counts[(counts.sido == "서울") & (counts.year == 2020)].iloc[0]
    assert seoul_2020["cases"] == 3
    assert seoul_2020["patients"] == 30
    seoul_2021 = counts[(counts.sido == "서울") & (counts.year == 2021)].iloc[0]
    assert seoul_2021["cases"] == 0


def test_build_panel_has_no_duplicate_sido_year_keys_and_full_grid():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-01-01", "issueenddate": "2018-01-01"},
    ])
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    panel = build_panel(haccp_df, fp_df)
    n_sido = 16
    n_years = YEAR_END - YEAR_START + 1
    assert len(panel) == n_sido * n_years
    assert not panel.duplicated(subset=["sido", "year"]).any()


def test_build_panel_computes_growth_rate_from_previous_year():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": f"c{i}", "issuedate": "2015-01-01", "issueenddate": "2030-01-01"}
        for i in range(10)
    ] + [
        {"area1": "서울특별시", "company": f"new{i}", "issuedate": "2020-01-01", "issueenddate": "2030-01-01"}
        for i in range(2)
    ])
    fp_df = pd.DataFrame(columns=["OCCRNC_AREA", "OCCRNC_YEAR", "OCCRNC_MM", "OCCRNC_CNT", "PATNT_CNT"])
    panel = build_panel(haccp_df, fp_df)
    row_2020 = panel[(panel.sido == "서울") & (panel.year == 2020)].iloc[0]
    assert row_2020["haccp_count"] == 12
    row_2019 = panel[(panel.sido == "서울") & (panel.year == 2019)].iloc[0]
    assert row_2019["haccp_count"] == 10
    assert abs(row_2020["haccp_growth_rate"] - 0.2) < 1e-9
