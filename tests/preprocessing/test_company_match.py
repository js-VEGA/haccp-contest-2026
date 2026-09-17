import pandas as pd
from src.preprocessing.company_match import (
    normalize_company_name, build_haccp_lookup, was_certified_in_year, match_recalls,
)


def test_normalize_company_name_strips_corp_suffixes_and_spaces():
    assert normalize_company_name("주식회사 도야지식품") == "도야지식품"
    assert normalize_company_name("(주)도야지식품") == "도야지식품"
    assert normalize_company_name("도야지식품 주식회사") == "도야지식품"


def test_normalize_company_name_handles_non_string_input():
    assert normalize_company_name(None) == ""
    assert normalize_company_name(float("nan")) == ""


def test_build_haccp_lookup_indexes_by_normalized_name():
    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "issuedate": "2020-01-01", "issueenddate": "2023-01-01"},
    ])
    lookup = build_haccp_lookup(haccp_df)
    assert "도야지식품" in lookup
    assert was_certified_in_year(lookup, "도야지식품", 2021) is True
    assert was_certified_in_year(lookup, "도야지식품", 2025) is False


def test_build_haccp_lookup_treats_2500_sentinel_as_open_ended():
    """실제 HACCP API는 만료없음을 issueenddate="2500-12-31" 로 표현한다.
    pandas Timestamp 상한(2262-04-11)에 걸려 NaT 로 유실되지 않아야 한다."""
    haccp_df = pd.DataFrame([
        {"company": "도야지식품", "issuedate": "2020-01-01", "issueenddate": "2500-12-31"},
    ])
    lookup = build_haccp_lookup(haccp_df)
    assert was_certified_in_year(lookup, "도야지식품", 2024) is True


def test_match_recalls_flags_certified_and_uncertified_companies():
    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "issuedate": "2020-01-01", "issueenddate": "2027-01-01"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)도야지식품", "CRET_DTM": "2026-01-01 00:00:00"},
        {"BSSHNM": "전혀다른업체", "CRET_DTM": "2026-01-01 00:00:00"},
    ])
    result = match_recalls(recall_df, haccp_df)
    assert bool(result.iloc[0]["haccp_certified_at_recall"]) is True
    assert bool(result.iloc[0]["matched_haccp_company"]) is True
    assert bool(result.iloc[1]["haccp_certified_at_recall"]) is False
    assert bool(result.iloc[1]["matched_haccp_company"]) is False
