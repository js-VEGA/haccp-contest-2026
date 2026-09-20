from unittest.mock import patch
import pandas as pd
import pytest


def test_main_runs_full_pipeline_and_saves_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from scripts import run_stage1

    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)신선미식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)가락푸드", "area1": "부산광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)동산음식", "area1": "부산광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)대구한식", "area1": "대구광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)경북식품", "area1": "대구광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
    ])
    # NOTE: the large "outbreak" PATNT_CNT values (450, 520, 480, ...) below are
    # load-bearing, not flavor. estimate_nb_alpha() raises ValueError on data
    # that is underdispersed relative to Poisson, and a panel of routine-sized
    # counts alone (without spikes) IS underdispersed. Do not "smooth" these
    # down (e.g. scaling everything by 1/10, 450 -> 45) -- that was measured to
    # flip the fixture into underdispersion and make specification_table() (via
    # fit_negative_binomial's default alpha estimation) raise inside this test,
    # surfacing only as an opaque ValueError from a test that otherwise just
    # asserts file existence. Keep the spikes large.
    fp_df = pd.DataFrame([
        # 서울: mix of normal cases and outbreaks
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "03",
         "OCCRNC_CNT": "2", "PATNT_CNT": "18"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "07",
         "OCCRNC_CNT": "15", "PATNT_CNT": "450"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "25"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "09",
         "OCCRNC_CNT": "12", "PATNT_CNT": "520"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "02",
         "OCCRNC_CNT": "2", "PATNT_CNT": "20"},
        # 부산: mix of normal cases and outbreaks
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "04",
         "OCCRNC_CNT": "1", "PATNT_CNT": "15"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "08",
         "OCCRNC_CNT": "14", "PATNT_CNT": "480"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "06",
         "OCCRNC_CNT": "2", "PATNT_CNT": "22"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "10",
         "OCCRNC_CNT": "10", "PATNT_CNT": "380"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "03",
         "OCCRNC_CNT": "3", "PATNT_CNT": "28"},
        # 대구: mix of normal cases and outbreaks
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "02",
         "OCCRNC_CNT": "2", "PATNT_CNT": "17"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "09",
         "OCCRNC_CNT": "11", "PATNT_CNT": "420"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "04",
         "OCCRNC_CNT": "1", "PATNT_CNT": "12"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "08",
         "OCCRNC_CNT": "13", "PATNT_CNT": "550"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "01",
         "OCCRNC_CNT": "3", "PATNT_CNT": "32"},
    ])
    reasons = ["세균수 기준 규격 부적합", "금속성이물 기준 규격 부적합"]
    recall_rows = []
    for grade, n_cert, n_uncert in [("1등급", 1, 3), ("2등급", 2, 2), ("3등급", 3, 1)]:
        for _ in range(n_cert):
            recall_rows.append({"BSSHNM": "(주)도야지식품", "RTRVL_GRDCD_NM": grade})
        for _ in range(n_uncert):
            recall_rows.append({"BSSHNM": "무인증업체", "RTRVL_GRDCD_NM": grade})
    recall_df = pd.DataFrame([
        {**row, "CRET_DTM": "2025-01-01 00:00:00", "PRDLST_TYPE": "가공식품",
         "RTRVLPRVNS": reasons[i % 2]}
        for i, row in enumerate(recall_rows)
    ])

    with patch("scripts.run_stage1.pd.read_parquet",
               side_effect=[haccp_df, fp_df, recall_df]):
        run_stage1.main()

    assert (tmp_path / "data" / "processed" / "panel_sido_year.parquet").exists()
    assert (tmp_path / "outputs" / "figures" / "fig3_haccp_density_trends.png").exists()
    assert (tmp_path / "outputs" / "report" / "stage1a_summary.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_summary.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_grade_by_cert.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_hazard_by_cert.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_hazard_coverage.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_tests.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_tenure.csv").exists()
    assert (tmp_path / "outputs" / "figures" / "fig4_grade_by_cert.png").exists()


def test_stage1a_failure_does_not_block_stage1b_artifacts(tmp_path, monkeypatch):
    # I1: a Stage 1-A exception (e.g. estimate_nb_alpha raising on
    # underdispersed data) must not prevent Stage 1-B's independent stream
    # from running and writing its own artifacts.
    monkeypatch.chdir(tmp_path)
    from scripts import run_stage1

    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)신선미식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)가락푸드", "area1": "부산광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)동산음식", "area1": "부산광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)대구한식", "area1": "대구광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
        {"company": "(주)경북식품", "area1": "대구광역시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
    ])
    # Same 3-sido/3-year shape as the successful-pipeline fixture above, but with
    # the outbreak-spike rows removed -- routine-sized counts alone are
    # underdispersed, so estimate_nb_alpha() inside Stage 1-A's
    # specification_table() raises. Multiple sidos/years avoids the perfect
    # separation a single-sido fixture triggers in the Poisson fit.
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "03",
         "OCCRNC_CNT": "2", "PATNT_CNT": "18"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "25"},
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "02",
         "OCCRNC_CNT": "2", "PATNT_CNT": "20"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "04",
         "OCCRNC_CNT": "1", "PATNT_CNT": "15"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "06",
         "OCCRNC_CNT": "2", "PATNT_CNT": "22"},
        {"OCCRNC_AREA": "부산", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "03",
         "OCCRNC_CNT": "3", "PATNT_CNT": "28"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "02",
         "OCCRNC_CNT": "2", "PATNT_CNT": "17"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2021", "OCCRNC_MM": "04",
         "OCCRNC_CNT": "1", "PATNT_CNT": "12"},
        {"OCCRNC_AREA": "대구", "OCCRNC_YEAR": "2022", "OCCRNC_MM": "01",
         "OCCRNC_CNT": "3", "PATNT_CNT": "32"},
    ])
    reasons = ["세균수 기준 규격 부적합", "금속성이물 기준 규격 부적합"]
    recall_rows = []
    for grade, n_cert, n_uncert in [("1등급", 1, 3), ("2등급", 2, 2), ("3등급", 3, 1)]:
        for _ in range(n_cert):
            recall_rows.append({"BSSHNM": "(주)도야지식품", "RTRVL_GRDCD_NM": grade})
        for _ in range(n_uncert):
            recall_rows.append({"BSSHNM": "무인증업체", "RTRVL_GRDCD_NM": grade})
    recall_df = pd.DataFrame([
        {**row, "CRET_DTM": "2025-01-01 00:00:00", "PRDLST_TYPE": "가공식품",
         "RTRVLPRVNS": reasons[i % 2]}
        for i, row in enumerate(recall_rows)
    ])

    with patch("scripts.run_stage1.pd.read_parquet",
               side_effect=[haccp_df, fp_df, recall_df]):
        with pytest.raises(SystemExit):
            run_stage1.main()

    # Stage 1-A's own artifact should NOT exist (it never got past the raise).
    assert not (tmp_path / "outputs" / "report" / "stage1a_summary.csv").exists()
    # Stage 1-B's artifacts must exist regardless -- the two streams are
    # independent evidence lines and one failing must not starve the other.
    assert (tmp_path / "outputs" / "report" / "stage1b_summary.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_grade_by_cert.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_tests.csv").exists()
