from unittest.mock import patch, MagicMock
import pandas as pd


def test_main_runs_full_pipeline_and_saves_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from scripts import run_stage1

    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
    ])
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)도야지식품", "CRET_DTM": "2025-01-01 00:00:00"},
    ])

    with patch("scripts.run_stage1.pd.read_parquet",
               side_effect=[haccp_df, fp_df, recall_df]):
        run_stage1.main()

    assert (tmp_path / "data" / "processed" / "panel_sido_year.parquet").exists()
    assert (tmp_path / "outputs" / "figures" / "fig3_haccp_density_trends.png").exists()
    assert (tmp_path / "outputs" / "report" / "stage1a_summary.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_summary.csv").exists()
