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
        lookup.setdefault(row["_key"], []).append((int(row["issue_year"]), int(row["end_year"])))
    return lookup


def was_certified_in_year(lookup: dict, company_key: str, year: int) -> bool:
    return any(start <= year <= end for start, end in lookup.get(company_key, []))


def match_recalls(recall_df: pd.DataFrame, haccp_df: pd.DataFrame) -> pd.DataFrame:
    lookup = build_haccp_lookup(haccp_df)
    df = recall_df.copy()
    df["_key"] = df["BSSHNM"].map(normalize_company_name)
    df["recall_year"] = pd.to_datetime(df["CRET_DTM"], errors="coerce").dt.year
    df["matched_haccp_company"] = df["_key"].isin(lookup.keys())
    df["haccp_certified_at_recall"] = df.apply(
        lambda r: was_certified_in_year(lookup, r["_key"], r["recall_year"])
        if pd.notna(r["recall_year"]) else False,
        axis=1,
    )
    return df
