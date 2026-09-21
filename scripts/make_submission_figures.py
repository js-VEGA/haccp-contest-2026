"""기획서 제출용 그림 4종 생성.

선행: scripts/run_stage1.py, scripts/analyze_item_linkage.py 실행 결과(outputs/report/)
출력: outputs/figures/submission/fig{1..4}_*.png (300dpi)

실행: .venv/Scripts/python.exe scripts/make_submission_figures.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.visualization import submission_figures as sf

REPORT = Path("outputs/report")
OUT = Path("outputs/figures/submission")


def _csv(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(REPORT / name, encoding="utf-8-sig", **kwargs)


def main() -> None:
    funnel = _csv("stage1d_linkage_funnel.csv")
    counts = dict(zip(funnel["단계"].str.strip(), funnel["건수"]))
    total = int(counts["분석 대상 회수 (2024~)"])
    firm = int(counts["업체명 기준 '인증업체' 회수"])
    item = int(counts["HACCP 인증 품목 회수 (지역+품목 모두 일치)"])

    by_type = _csv("stage1d_scope_by_product_type.csv").rename(columns={"PRDLST_TYPE": "품목유형"})
    sf.plot_linkage_funnel(total, firm, item, by_type, OUT / "fig1_linkage_funnel.png")

    panel = pd.read_parquet("data/processed/panel_sido_year.parquet")
    spec = _csv("stage1a_summary.csv")
    sf.plot_why_undetermined(panel, spec, OUT / "fig2_why_undetermined.png")

    scope_hazard = _csv("stage1d_scope_hazard.csv", index_col=0)
    ccp = _csv("stage1d_hazard_to_ccp.csv")
    sf.plot_hazard_to_ccp(scope_hazard, ccp, OUT / "fig3_hazard_to_ccp.png")

    triggers = _csv("stage1d_trigger_list.csv")
    first = triggers.iloc[0]
    date = pd.Timestamp(str(first["회수등록일시"])[:10])
    example = {
        "회수등록일": f"{date.year}.{date.month}.{date.day}",
        "품목": first["품목"],
        "회수사유": first["회수사유"],
        "인증번호": first["인증번호"].replace(";", ", "),
        "위해요소": f"{first['위해요소']} 위해",
        "점검지점": first["우선 점검 관리지점"].replace(", ", "\n"),
    }
    stats = {"인증업체회수": firm, "인증품목회수": item, "품목밖비율": (firm - item) / firm}
    sf.plot_system_flow(example, stats, OUT / "fig4_system_flow.png")

    for p in sorted(OUT.glob("*.png")):
        print("저장:", p)


if __name__ == "__main__":
    main()
