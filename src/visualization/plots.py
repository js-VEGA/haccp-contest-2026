"""공통 시각화 함수. matplotlib Agg 백엔드로 파일에만 저장한다(화면 표시 없음)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import pandas as pd


def plot_parallel_trends(panel: pd.DataFrame, out_path: str) -> None:
    """처치군(treated==1 을 한 번이라도 경험한 시도) vs 대조군의 연도별
    평균 patients 추이를 그린다."""
    ever_treated = set(panel.loc[panel["treated"] == 1, "sido"])
    df = panel.copy()
    df["group"] = df["sido"].apply(lambda s: "처치군" if s in ever_treated else "대조군")
    yearly = df.groupby(["group", "year"])["patients"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    for group, sub in yearly.groupby("group"):
        ax.plot(sub["year"], sub["patients"], marker="o", label=group)
    ax.set_xlabel("연도")
    ax.set_ylabel("평균 식중독 환자수")
    ax.set_title("Parallel Trends: 처치군 vs 대조군")
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
