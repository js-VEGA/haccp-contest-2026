"""Stage 1-B: 2024~2026 회수 레코드 중 HACCP 인증업체 비중 리포트.

정식 PSM 매칭 비교는 전체 미인증 업체 목록(분모)이 없어 이번 단계에서는
불가능하다(설계문서 3절). 대신 회수 발생 업체 중 HACCP 인증업체가 차지하는
비중을 절대 수치로 보고한다. 분모 데이터 확보 후 "인증업체가 전체
식품업체에서 차지하는 비중"과 비교해 과소/과대 대표 여부를 판단하는 것이
후속 작업이다.
"""
from pathlib import Path

import pandas as pd

WINDOW_START_YEAR = 2024


def summarize(matched_recalls: pd.DataFrame) -> dict:
    df = matched_recalls[matched_recalls["recall_year"] >= WINDOW_START_YEAR]
    total = len(df)
    matched = int(df["matched_haccp_company"].sum())
    certified_at_recall = int(df["haccp_certified_at_recall"].sum())
    return {
        "window_start_year": WINDOW_START_YEAR,
        "total_recalls": total,
        "matched_to_any_haccp_record": matched,
        "match_rate": matched / total if total else 0.0,
        "certified_at_time_of_recall": certified_at_recall,
        "certified_at_recall_rate": certified_at_recall / total if total else 0.0,
    }


def save_report(summary: dict, path: str = "outputs/report/stage1b_summary.csv") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(out, index=False)
