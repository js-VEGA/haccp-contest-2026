"""Stage 1-A/1-B 전체 파이프라인 실행.

사용법: .venv/Scripts/python.exe scripts/run_stage1.py
(사전에 scripts/collect_all.py 로 data/raw/ 가 채워져 있어야 한다)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src.preprocessing.build_panel import build_panel, save as save_panel  # noqa: E402
from src.preprocessing.company_match import match_recalls  # noqa: E402
from src.analysis.stage1a_did import specification_table  # noqa: E402
from src.analysis.stage1b_representation import (  # noqa: E402
    WINDOW_START_YEAR, summarize, save_report,
)
from src.analysis.stage1b_hazard import deep_dive_report, save_deep_dive  # noqa: E402
from src.visualization.plots import (  # noqa: E402
    plot_certification_density_trends, plot_grade_by_certification,
)

HACCP_PATH = "data/raw/haccp/certifications.parquet"
FOOD_POISONING_PATH = "data/raw/foodsafety/food_poisoning.parquet"
RECALL_PATH = "data/raw/foodsafety/recalls.parquet"


def main() -> None:
    haccp_df = pd.read_parquet(HACCP_PATH)
    fp_df = pd.read_parquet(FOOD_POISONING_PATH)
    recall_df = pd.read_parquet(RECALL_PATH)

    print("[1/5] 시도x연도 패널 구축...")
    panel = build_panel(haccp_df, fp_df)
    save_panel(panel)

    print("[2/5] Stage 1-A: 설정 비교표(Poisson/NegBin, 시차 포함) 산출...")
    stage1a_summary = specification_table(panel)
    Path_report = Path("outputs/report")
    Path_report.mkdir(parents=True, exist_ok=True)
    stage1a_summary.to_csv(Path_report / "stage1a_summary.csv", index=False)
    print(stage1a_summary)

    plot_certification_density_trends(panel, "outputs/figures/fig3_haccp_density_trends.png")

    print("[3/5] Stage 1-B: 업체명 조인 및 대표성 리포트...")
    matched = match_recalls(recall_df, haccp_df)
    stage1b_summary = summarize(matched)
    save_report(stage1b_summary)
    print(stage1b_summary)

    print("[4/5] Stage 1-B 심화: 등급·위해요소 교차분석...")
    window = matched[matched["recall_year"] >= WINDOW_START_YEAR]
    deep = deep_dive_report(window)
    save_deep_dive(deep)
    plot_grade_by_certification(deep["grade_table"],
                                "outputs/figures/fig4_grade_by_cert.png")
    print(deep["grade_table"].to_string())
    print("등급 카이제곱:", deep["grade_chi2"])
    print("순서형(품목통제):", deep["ordinal_controlled"])

    print("[5/5] 완료. outputs/figures/, outputs/report/ 확인.")


if __name__ == "__main__":
    from pathlib import Path
    main()
