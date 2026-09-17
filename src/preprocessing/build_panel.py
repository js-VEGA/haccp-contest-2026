"""시도×연도 패널 구축 (Stage 1-A 입력).

원래 설계(설계문서 1-A)는 처치변수로 인증률(인증업체수/전체식품업체수)을
썼으나, 분모인 전국일반음식점 데이터를 아직 확보하지 못했다(설계문서 3절).
이 버전은 **인증업체수 자체의 전년대비 증가율**을 처치변수 프록시로 쓴다.
분모 데이터 확보 후 정식 인증률로 교체하는 것은 후속 작업이다.
"""
from pathlib import Path

import pandas as pd

from src.preprocessing.region_codes import STANDARD_SIDO, normalize_sido

YEAR_START = 2010
YEAR_END = 2025  # 2026년은 연중 데이터라 연간 비교에서 제외


def _haccp_active_counts(haccp_df: pd.DataFrame) -> pd.DataFrame:
    """연도별로 유효했던(issuedate<=year<=issueenddate) 고유 업체 수를 시도별로 집계."""
    df = haccp_df.copy()
    df["sido"] = df["area1"].map(normalize_sido)
    # pandas Timestamp의 상한은 2262-04-11이라 실제 API가 쓰는 "만료없음"
    # 센티널 값인 2500-12-31 이 pd.to_datetime을 거치면 NaT가 되어 조용히
    # 유실된다. issuedate/issueenddate는 항상 YYYY-MM-DD 형식이므로
    # Timestamp를 거치지 않고 연도 문자열만 직접 추출한다.
    df["issue_year"] = pd.to_numeric(df["issuedate"].astype(str).str.slice(0, 4), errors="coerce")
    df["end_year"] = pd.to_numeric(df["issueenddate"].astype(str).str.slice(0, 4), errors="coerce")
    df = df.dropna(subset=["sido", "issue_year", "end_year"])

    rows = []
    for year in range(YEAR_START, YEAR_END + 1):
        active = df[(df["issue_year"] <= year) & (df["end_year"] >= year)]
        counts = active.groupby("sido")["company"].nunique()
        for sido in STANDARD_SIDO:
            rows.append({"sido": sido, "year": year, "haccp_count": int(counts.get(sido, 0))})
    return pd.DataFrame(rows)


def _food_poisoning_counts(fp_df: pd.DataFrame) -> pd.DataFrame:
    """연도×시도별 식중독 발생건수·환자수 합계. 미보고 조합은 0으로 채운다."""
    df = fp_df.copy()
    grid = pd.MultiIndex.from_product(
        [STANDARD_SIDO, range(YEAR_START, YEAR_END + 1)], names=["sido", "year"]
    ).to_frame(index=False)

    if df.empty:
        merged = grid.copy()
        merged["cases"] = 0.0
        merged["patients"] = 0.0
        return merged

    df["sido"] = df["OCCRNC_AREA"].map(normalize_sido)
    df["year"] = pd.to_numeric(df["OCCRNC_YEAR"], errors="coerce")
    df["cases"] = pd.to_numeric(df["OCCRNC_CNT"], errors="coerce").fillna(0)
    df["patients"] = pd.to_numeric(df["PATNT_CNT"], errors="coerce").fillna(0)
    df = df.dropna(subset=["sido", "year"])
    df["year"] = df["year"].astype(int)

    agg = df.groupby(["sido", "year"])[["cases", "patients"]].sum().reset_index()
    merged = grid.merge(agg, on=["sido", "year"], how="left")
    merged[["cases", "patients"]] = merged[["cases", "patients"]].fillna(0)
    return merged


def build_panel(haccp_df: pd.DataFrame, fp_df: pd.DataFrame) -> pd.DataFrame:
    haccp_panel = _haccp_active_counts(haccp_df)
    fp_panel = _food_poisoning_counts(fp_df)
    panel = haccp_panel.merge(fp_panel, on=["sido", "year"], how="outer")
    panel = panel.sort_values(["sido", "year"]).reset_index(drop=True)

    panel["haccp_count_prev"] = panel.groupby("sido")["haccp_count"].shift(1)
    panel["haccp_growth_rate"] = (
        (panel["haccp_count"] - panel["haccp_count_prev"]) / panel["haccp_count_prev"]
    )
    return panel


def save(panel: pd.DataFrame, path: str = "data/processed/panel_sido_year.parquet") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
