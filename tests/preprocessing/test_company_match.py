import pandas as pd
from src.preprocessing.company_match import (
    normalize_company_name, build_haccp_lookup, was_certified_in_year, match_recalls,
    years_since_certification,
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


def test_build_haccp_lookup_does_not_create_empty_string_entry_for_null_company():
    """company가 None/NaN인 행은 normalize_company_name이 "" 를 반환하는데,
    이 ""를 lookup에 그대로 넣으면 회수 쪽 BSSHNM이 null인 레코드가 전부
    이 키에 우연히 매칭되어버린다."""
    haccp_df = pd.DataFrame([
        {"company": None, "issuedate": "2020-01-01", "issueenddate": "2027-01-01"},
        {"company": "정상업체", "issuedate": "2020-01-01", "issueenddate": "2027-01-01"},
    ])
    lookup = build_haccp_lookup(haccp_df)
    assert "" not in lookup
    assert "정상업체" in lookup


def test_match_recalls_does_not_match_null_bsshnm_against_null_haccp_company():
    """HACCP 쪽에 company가 null인 행이 있어도, 회수 쪽 BSSHNM이 null인 행을
    그 행과 매칭시키면 안 된다(둘 다 정규화하면 "" 이 되기 때문)."""
    haccp_df = pd.DataFrame([
        {"company": None, "issuedate": "2020-01-01", "issueenddate": "2027-01-01"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": None, "CRET_DTM": "2026-01-01 00:00:00"},
    ])
    result = match_recalls(recall_df, haccp_df)
    assert bool(result.iloc[0]["matched_haccp_company"]) is False
    assert bool(result.iloc[0]["haccp_certified_at_recall"]) is False


def test_match_recalls_distinguishes_matched_company_from_certified_at_recall():
    """matched_haccp_company(업체명이 HACCP 명단에 있음)와
    haccp_certified_at_recall(그 회수 시점에 인증이 유효했음)은 서로 다른
    질문이다. 인증 기간 밖에서 회수가 발생한 경우 전자는 True, 후자는
    False 여야 한다."""
    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "issuedate": "2020-01-01", "issueenddate": "2022-01-01"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)도야지식품", "CRET_DTM": "2026-01-01 00:00:00"},
    ])
    result = match_recalls(recall_df, haccp_df)
    assert bool(result.iloc[0]["matched_haccp_company"]) is True
    assert bool(result.iloc[0]["haccp_certified_at_recall"]) is False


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


def test_match_recalls_adds_years_since_latest_cert_column():
    haccp_df = pd.DataFrame([
        {"company": "주식회사 갑", "issuedate": "2020-01-01",
         "issueenddate": "2500-12-31"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)갑", "CRET_DTM": "2024-05-01 00:00:00"},
        {"BSSHNM": "없는업체", "CRET_DTM": "2024-05-01 00:00:00"},
    ])
    matched = match_recalls(recall_df, haccp_df)
    assert matched.loc[0, "years_since_latest_cert"] == 4
    assert pd.isna(matched.loc[1, "years_since_latest_cert"])
