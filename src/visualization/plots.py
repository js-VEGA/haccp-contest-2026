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


def plot_grade_by_certification(grade_table: pd.DataFrame, out_path: str,
                                ordinal_controlled: dict | None = None) -> None:
    """회수 등급별 HACCP 인증업체 비율. 등급은 1등급(위해 큼)에서
    3등급(경미) 순이므로, 오른쪽으로 갈수록 비율이 높아지면 인증업체의
    회수가 덜 심각한 쪽에 몰린다는 뜻이다.

    이 그림이 그리는 인증업체 비율은 품목유형을 통제하지 않은 수치다.
    품목유형(가공식품/축산물 등)을 통제하면 이 효과는 크게 줄고 통계적
    유의성도 잃는다 -- `ordinal_controlled`(stage1b_hazard.ordinal_summary의
    출력, 품목유형 통제 모형)를 넘기면 그 사실을 그림 위에 각주로 박아,
    이 그림만 떼어내 보고서에 옮겨도 통제 결과를 함께 보게 만든다.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(grade_table["grade"], grade_table["certified_rate"] * 100)
    ax.set_xlabel("회수 등급 (1등급: 위해 가장 큼)")
    ax.set_ylabel("HACCP 인증업체 비율 (%)")
    ax.set_title("회수 등급별 HACCP 인증업체 비율 (품목유형 통제 없음)")
    for x, rate, n_unc, n_cert in zip(
        grade_table["grade"], grade_table["certified_rate"],
        grade_table["uncertified"], grade_table["certified"],
    ):
        ax.text(x, rate * 100 + 1, f"{rate * 100:.1f}%\n(n={n_unc + n_cert})",
                ha="center", va="bottom")
    ax.set_ylim(0, 100)

    if ordinal_controlled is not None:
        footnote = (
            f"주: 위 비율은 품목유형 미통제. 품목유형 통제 순서형 로짓에서는 "
            f"OR={ordinal_controlled['odds_ratio']:.2f} "
            f"(95% CI [{ordinal_controlled['ci_low']:.2f}, "
            f"{ordinal_controlled['ci_high']:.2f}], "
            f"p={ordinal_controlled['pvalue']:.3f}) -- 통제 전 대비 효과가 "
            f"축소되고 유의성을 상실한다."
        )
        fig.text(0.5, -0.05, footnote, ha="center", va="top", fontsize=8, wrap=True)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
