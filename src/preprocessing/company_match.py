"""업체명 정규화 및 회수(I0490) <-> HACCP 인증업체 조인 (Stage 1-B 입력).

업체명에 법인격 표기(주식회사/(주)/영농조합법인 등)와 공백 차이가 있어
정확 문자열 비교로는 매칭률이 낮다. 법인격 표기를 제거한 키로 매칭한다.
정규화만으로 못 잡는 잔여 불일치(오탈자 등)는 조인율 리포트로 투명하게
남긴다(설계문서 1-B 참고) — 이 모듈이 100% 매칭을 보장하지는 않는다.
"""
import re

import pandas as pd

_CORP_SUFFIXES = [
    "농업회사법인", "영농조합법인", "주식회사", "유한회사", "협동조합",
    "합자회사", "합명회사", "(주)", "(유)", "㈜",
]


def normalize_company_name(name) -> str:
    if not isinstance(name, str):
        return ""
    key = name
    for suffix in _CORP_SUFFIXES:
        key = key.replace(suffix, "")
    return re.sub(r"\s+", "", key).strip()


def build_haccp_lookup(haccp_df: pd.DataFrame) -> dict:
    df = haccp_df.copy()
    df["_key"] = df["company"].map(normalize_company_name)
    # pandas Timestamp의 상한은 2262-04-11이라 실제 API가 쓰는 "만료없음"
    # 센티널 값인 2500-12-31 이 pd.to_datetime을 거치면 NaT가 되어 조용히
    # 유실된다. issuedate/issueenddate는 항상 YYYY-MM-DD 형식이므로
    # Timestamp를 거치지 않고 연도 문자열만 직접 추출한다.
    df["issue_year"] = pd.to_numeric(df["issuedate"].astype(str).str.slice(0, 4), errors="coerce")
    df["end_year"] = pd.to_numeric(df["issueenddate"].astype(str).str.slice(0, 4), errors="coerce")
    lookup: dict = {}
    for _, row in df.dropna(subset=["issue_year", "end_year"]).iterrows():
        key = row["_key"]
        if not key:
            # 정규화 결과가 빈 문자열(원본 업체명이 null/비문자열)인 행은
            # 스킵한다. 이걸 그대로 넣으면 회수 데이터 쪽 BSSHNM이 null인
            # 레코드가 전부 이 "" 키에 우연히 매칭되어버린다.
            continue
        lookup.setdefault(key, []).append((int(row["issue_year"]), int(row["end_year"])))
    return lookup


def was_certified_in_year(lookup: dict, company_key: str, year: int) -> bool:
    return any(start <= year <= end for start, end in lookup.get(company_key, []))


def years_since_certification(lookup: dict, company_key: str, year: int):
    """해당 연도에 유효한 인증 중 가장 최근 발급분 기준 경과 연수.

    한 업체가 여러 인증을 보유할 수 있으므로, 회수 시점에 유효한 인증들 중
    가장 나중에 발급된 것을 기준으로 삼는다.
    """
    valid = [start for start, end in lookup.get(company_key, []) if start <= year <= end]
    if not valid:
        return None
    return int(year - max(valid))


def match_recalls(recall_df: pd.DataFrame, haccp_df: pd.DataFrame) -> pd.DataFrame:
    lookup = build_haccp_lookup(haccp_df)
    df = recall_df.copy()
    df["_key"] = df["BSSHNM"].map(normalize_company_name)
    df["recall_year"] = pd.to_datetime(df["CRET_DTM"], errors="coerce").dt.year
    df["matched_haccp_company"] = df["_key"].isin(lookup.keys())
    # 빈 문자열 키는 절대 매칭으로 치지 않는다(방어적 처리). build_haccp_lookup이
    # ""를 lookup에 절대 넣지 않으므로 원칙적으로 위 isin에서 이미 False가
    # 되지만, 명시적으로 한 번 더 강제해 향후 lookup 쪽 구현이 바뀌어도
    # 안전하도록 한다.
    df.loc[df["_key"] == "", "matched_haccp_company"] = False
    df["haccp_certified_at_recall"] = df.apply(
        lambda r: was_certified_in_year(lookup, r["_key"], r["recall_year"])
        if pd.notna(r["recall_year"]) and r["_key"] != "" else False,
        axis=1,
    )
    df["years_since_latest_cert"] = df.apply(
        lambda r: years_since_certification(lookup, r["_key"], r["recall_year"])
        if pd.notna(r["recall_year"]) and r["_key"] != "" else None,
        axis=1,
    )
    return df
