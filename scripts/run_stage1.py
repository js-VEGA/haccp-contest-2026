"""Stage 1-A/1-B 전체 파이프라인 실행.

사용법: .venv/Scripts/python.exe scripts/run_stage1.py
(사전에 scripts/collect_all.py 로 data/raw/ 가 채워져 있어야 한다)

Stage 1-A(패널 회귀)와 Stage 1-B(회수 데이터 심화)는 기획서상 서로 독립된
두 증거 라인이다. 한쪽이 실패해도 다른 쪽 산출물은 최신 상태로 갱신돼야
하므로, 두 스트림을 각각 try/except로 감싸 서로의 실패로부터 격리한다
(자세한 배경은 설계문서 1-A/1-B 계획 참고). estimate_nb_alpha가 과소산포
데이터에서 ValueError를 내는 계약 자체는 건드리지 않는다 -- 여기서 잡아서
콘솔에 큰 글씨로 보여줄 뿐이다.
"""
import sys
import traceback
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

REPORT_DIR = Path("outputs/report")


def _print_stream_failure(stream_name: str, exc: Exception) -> None:
    banner = "!" * 70
    print(banner)
    print(f"[실패] {stream_name} 스트림이 예외로 중단됐다 -- 이 스트림의 산출물은")
    print("       이전 실행분(있다면)이 그대로 남아 있으니 갱신 여부를 확인할 것.")
    print(banner)
    traceback.print_exc()
    print(banner)


def _run_stage1a(haccp_df: pd.DataFrame, fp_df: pd.DataFrame) -> None:
    print("[1/2] Stage 1-A: 시도x연도 패널 구축 및 설정 비교표 산출...")
    panel = build_panel(haccp_df, fp_df)
    save_panel(panel)

    stage1a_summary = specification_table(panel)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stage1a_summary.to_csv(REPORT_DIR / "stage1a_summary.csv", index=False)
    print(stage1a_summary)

    plot_certification_density_trends(panel, "outputs/figures/fig3_haccp_density_trends.png")
    print("Stage 1-A 완료.")


def _run_stage1b(haccp_df: pd.DataFrame, recall_df: pd.DataFrame) -> None:
    print("[2/2] Stage 1-B: 업체명 조인, 대표성 리포트, 등급·위해요소 심화분석...")
    matched = match_recalls(recall_df, haccp_df)
    stage1b_summary = summarize(matched)
    save_report(stage1b_summary)
    print(stage1b_summary)

    window = matched[matched["recall_year"] >= WINDOW_START_YEAR]
    deep = deep_dive_report(window)
    save_deep_dive(deep)
    plot_grade_by_certification(deep["grade_table"],
                                "outputs/figures/fig4_grade_by_cert.png",
                                ordinal_controlled=deep["ordinal_controlled"])
    print(deep["grade_table"].to_string())
    print("등급 카이제곱:", deep["grade_chi2"])
    print("위해요소 카이제곱(3범주 분해):", deep["hazard_chi2_genuine_classes"])
    print("위해요소 카이제곱(생물학적 vs 나머지):", deep["hazard_chi2_biological_vs_rest"])
    print("순서형(품목통제):", deep["ordinal_controlled"])
    print("Stage 1-B 완료.")


def main() -> None:
    haccp_df = pd.read_parquet(HACCP_PATH)
    fp_df = pd.read_parquet(FOOD_POISONING_PATH)
    recall_df = pd.read_parquet(RECALL_PATH)

    stage1a_ok = True
    try:
        _run_stage1a(haccp_df, fp_df)
    except Exception as exc:  # noqa: BLE001 -- 의도적으로 폭넓게 잡아 Stream B를 보호한다
        stage1a_ok = False
        _print_stream_failure("Stage 1-A", exc)

    stage1b_ok = True
    try:
        _run_stage1b(haccp_df, recall_df)
    except Exception as exc:  # noqa: BLE001
        stage1b_ok = False
        _print_stream_failure("Stage 1-B", exc)

    print("=" * 70)
    print(f"Stage 1-A: {'성공' if stage1a_ok else '실패 (위 로그 확인)'}")
    print(f"Stage 1-B: {'성공' if stage1b_ok else '실패 (위 로그 확인)'}")
    print("완료. outputs/figures/, outputs/report/ 확인.")
    if not (stage1a_ok and stage1b_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
