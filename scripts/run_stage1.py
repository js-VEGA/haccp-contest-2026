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
from src.analysis.stage1a_did import (  # noqa: E402
    association_summary, fit_poisson, fit_negative_binomial,
)
from src.analysis.stage1b_representation import summarize, save_report  # noqa: E402
from src.visualization.plots import plot_certification_density_trends  # noqa: E402

HACCP_PATH = "data/raw/haccp/certifications.parquet"
FOOD_POISONING_PATH = "data/raw/foodsafety/food_poisoning.parquet"
RECALL_PATH = "data/raw/foodsafety/recalls.parquet"


def main() -> None:
    haccp_df = pd.read_parquet(HACCP_PATH)
    fp_df = pd.read_parquet(FOOD_POISONING_PATH)
    recall_df = pd.read_parquet(RECALL_PATH)

    print("[1/4] 시도x연도 패널 구축...")
    panel = build_panel(haccp_df, fp_df)
    save_panel(panel)

    print("[2/4] Stage 1-A: Poisson/NegBin 연관성(association) 추정...")
    poisson_result = fit_poisson(panel)
    try:
        negbin_result = fit_negative_binomial(panel)
        stage1a_summary = pd.DataFrame([
            {"model": "poisson", **association_summary(poisson_result)},
            {"model": "negative_binomial", **association_summary(negbin_result)},
        ])
    except ValueError as e:
        # Data is underdispersed; NB2 not appropriate. Use Poisson only.
        print(f"Warning: {e}")
        print("Using Poisson model only.")
        stage1a_summary = pd.DataFrame([
            {"model": "poisson", **association_summary(poisson_result)},
        ])
    Path_report = Path("outputs/report")
    Path_report.mkdir(parents=True, exist_ok=True)
    stage1a_summary.to_csv(Path_report / "stage1a_summary.csv", index=False)
    print(stage1a_summary)

    plot_certification_density_trends(panel, "outputs/figures/fig3_haccp_density_trends.png")

    print("[3/4] Stage 1-B: 업체명 조인 및 대표성 리포트...")
    matched = match_recalls(recall_df, haccp_df)
    stage1b_summary = summarize(matched)
    save_report(stage1b_summary)
    print(stage1b_summary)

    print("[4/4] 완료. outputs/figures/, outputs/report/ 확인.")


if __name__ == "__main__":
    from pathlib import Path
    main()
