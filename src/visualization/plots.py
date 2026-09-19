"""공통 시각화 함수. matplotlib Agg 백엔드로 파일에만 저장한다(화면 표시 없음)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import pandas as pd


def plot_certification_density_trends(panel: pd.DataFrame, out_path: str) -> None:
    """시도별 시평균 HACCP 인증업체수 기준 상/하위 그룹의 연도별 평균
    식중독 환자수 추이를 그린다. 기술통계용 시각화이며 DiD의 평행추세
    가정을 검정하는 그림이 아니다 (연속형 연관성 분석으로 전환했으므로
    이분형 처치/대조군 구분이 존재하지 않는다)."""
    sido_avg = panel.groupby("sido")["haccp_count"].mean()
    high_density = set(sido_avg[sido_avg >= sido_avg.median()].index)
    df = panel.copy()
    df["group"] = df["sido"].apply(lambda s: "인증밀도 상위" if s in high_density else "인증밀도 하위")
    yearly = df.groupby(["group", "year"])["patients"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    for group, sub in yearly.groupby("group"):
        ax.plot(sub["year"], sub["patients"], marker="o", label=group)
    ax.set_xlabel("연도")
    ax.set_ylabel("평균 식중독 환자수")
    ax.set_title("HACCP 인증업체 밀도 상/하위 지역의 식중독 환자수 추이")
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
