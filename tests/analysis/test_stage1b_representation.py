import pandas as pd
from src.analysis.stage1b_representation import summarize


def test_summarize_computes_rates_within_2024_2026_window():
    df = pd.DataFrame([
        {"recall_year": 2024, "matched_haccp_company": True, "haccp_certified_at_recall": True},
        {"recall_year": 2025, "matched_haccp_company": False, "haccp_certified_at_recall": False},
        {"recall_year": 2020, "matched_haccp_company": True, "haccp_certified_at_recall": True},
    ])
    summary = summarize(df)
    assert summary["total_recalls"] == 2
    assert summary["matched_to_any_haccp_record"] == 1
    assert summary["match_rate"] == 0.5
    assert summary["certified_at_time_of_recall"] == 1
    assert summary["certified_at_recall_rate"] == 0.5


def test_summarize_handles_empty_window_without_dividing_by_zero():
    df = pd.DataFrame([
        {"recall_year": 2020, "matched_haccp_company": True, "haccp_certified_at_recall": True},
    ])
    summary = summarize(df)
    assert summary["total_recalls"] == 0
    assert summary["match_rate"] == 0.0
