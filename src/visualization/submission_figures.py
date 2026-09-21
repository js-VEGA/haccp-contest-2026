"""기획서 제출용 그림 4종.

hwpx 문서에 삽입해 인쇄되는 정적 PNG(300dpi, 흰 바탕)를 만든다. 인쇄물이므로
호버·다크모드는 없고, 읽어야 할 값은 모두 그림 안에 직접 표기한다.

표기 규칙 (dataviz 스킬 기준):
- 강조 계열은 파랑(범주 1번), 두 번째 계열은 주황(범주 2번). 흰 바탕에서
  validate_palette.js로 검증 통과(색각이상 ΔE 24.7, 정상시각 ΔE 33.6).
- 강조하지 않는 맥락 요소는 회색. 색이 아니라 직접 라벨이 정체를 알려준다.
- 막대는 기준선 쪽이 직각, 값 끝만 둥글다. 맞닿는 조각 사이는 2px 바탕색 간격.
- 글자는 데이터 색을 쓰지 않는다 (먹색·보조색·흐린색 세 단계만).
- 축·격자는 가는 실선, 바탕보다 한 단계만 진하게.

축 위치를 fig.add_axes로 고정한다. tight_layout을 쓰면 축 크기가 저장 직전에
바뀌어, 픽셀 단위로 계산한 간격·둥글림이 어긋난다.
"""
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

FONT = "Malgun Gothic"  # Noto Sans KR은 가변 글꼴(VF)이라 matplotlib이 굵기를 못 고른다
DPI = 300
WIDTH_IN = 6.8          # A4 본문 폭(약 17cm)에 맞춤

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY_MID = "#a8a69e"
GRAY_LIGHT = "#e1e0d9"
BLUE_TINT = "#e8f1fc"

GAP_PX = 2              # 96dpi 화면 기준 픽셀 → 인쇄 dpi로 환산
RADIUS_PX = 4
MAX_BAR_PX = 24
CARD_WRAP_CHARS = 17    # 그림 4 적용 예 카드 한 줄 최대 글자 수 (7.2pt 기준)

matplotlib.rcParams.update({
    "font.family": FONT,
    "axes.unicode_minus": False,
    "font.size": 8,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": INK2,
    "savefig.facecolor": SURFACE,
})


# ---------------------------------------------------------------- 공통 도구

def _screen_px(px: float) -> float:
    """스킬의 픽셀 규격(96dpi 화면 기준)을 저장 dpi의 픽셀로 바꾼다."""
    return px * DPI / 96


def px_to_data(ax, px_x: float = 0.0, px_y: float = 0.0) -> tuple[float, float]:
    """화면 픽셀 길이를 이 축의 데이터 단위 길이로 바꾼다.

    축 위치와 한계(xlim/ylim)가 확정된 뒤에 불러야 한다.
    """
    inv = ax.transData.inverted()
    x0, y0 = inv.transform((0, 0))
    x1, y1 = inv.transform((_screen_px(px_x), _screen_px(px_y)))
    return abs(x1 - x0), abs(y1 - y0)


def hbar_segment(ax, y: float, left: float, width: float, height: float,
                 color: str, round_end: bool) -> None:
    """가로 막대 조각 하나. round_end면 오른쪽(값 끝) 모서리만 둥글린다."""
    if width <= 0:
        return
    rx, ry = px_to_data(ax, RADIUS_PX, RADIUS_PX)
    if not round_end or width <= 2 * rx:
        ax.add_patch(Rectangle((left, y - height / 2), width, height,
                               facecolor=color, edgecolor="none", zorder=3))
        return
    ax.add_patch(FancyBboxPatch(
        (left, y - height / 2), width, height,
        boxstyle=f"round,pad=0,rounding_size={rx}",
        mutation_aspect=ry / rx, facecolor=color, edgecolor="none", zorder=3))
    # 왼쪽 절반을 직사각형으로 덮어 기준선 쪽 모서리를 직각으로 되돌린다.
    ax.add_patch(Rectangle((left, y - height / 2), width - rx, height,
                           facecolor=color, edgecolor="none", zorder=3))


def stacked_hbar(ax, y: float, values: list[float], colors: list[str],
                 height: float, left: float = 0.0) -> list[tuple[float, float]]:
    """조각 사이에 2px 바탕색 간격을 둔 누적 가로 막대. 각 조각의 (시작, 끝)을 돌려준다."""
    gap, _ = px_to_data(ax, GAP_PX, 0)
    spans = []
    nonzero = [i for i, v in enumerate(values) if v > 0]
    cursor = left
    for i, (value, color) in enumerate(zip(values, colors)):
        if value <= 0:
            spans.append((cursor, cursor))
            continue
        start = cursor + (gap / 2 if i != nonzero[0] else 0)
        end = cursor + value - (gap / 2 if i != nonzero[-1] else 0)
        hbar_segment(ax, y, start, end - start, height, color,
                     round_end=(i == nonzero[-1]))
        spans.append((start, end))
        cursor += value
    return spans


def bar_height(ax, fraction_of_slot: float = 0.6, slot: float = 1.0) -> float:
    """슬롯의 일정 비율로 막대 두께를 정하되 24px를 넘지 않게 한다."""
    _, cap = px_to_data(ax, 0, MAX_BAR_PX)
    return min(slot * fraction_of_slot, cap)


def text_fits(ax, text: str, span_data: float, fontsize: float, pad_px: float = 6) -> bool:
    """글자가 막대 조각 안에 여백을 두고 들어가는지 실제 렌더 폭으로 잰다."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    t = ax.text(0, 0, text, fontsize=fontsize)
    width_px = t.get_window_extent(renderer=renderer).width
    t.remove()
    span_px = abs(ax.transData.transform((span_data, 0))[0]
                  - ax.transData.transform((0, 0))[0])
    return width_px + 2 * _screen_px(pad_px) <= span_px


def hairline_axis(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(length=0, labelsize=7.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def header(fig, title: str, subtitle: str) -> None:
    fig.text(0.035, 0.965, title, fontsize=11, fontweight="bold", va="top", color=INK)
    fig.text(0.035, 0.965 - 0.30 / fig.get_figheight(), subtitle,
             fontsize=8, va="top", color=INK2)


def footer(fig, source: str) -> None:
    fig.text(0.035, 0.02, source, fontsize=6.5, color=MUTED, va="bottom")


def legend_row(fig, x: float, y: float, items: list[tuple[str, str]],
               fontsize: float = 7.5) -> None:
    """그림 좌표 (x, y)에서 시작하는 가로 범례. 네모 견본 + 먹색 글자."""
    renderer = fig.canvas.get_renderer()
    fig_w_px = fig.get_figwidth() * fig.dpi
    sw = 0.012
    for color, label in items:
        fig.patches.append(FancyBboxPatch(
            (x, y - 0.012), sw, 0.024 * fig.get_figwidth() / fig.get_figheight() / 2.2,
            boxstyle="round,pad=0,rounding_size=0.002", transform=fig.transFigure,
            facecolor=color, edgecolor="none", figure=fig))
        t = fig.text(x + sw + 0.008, y, label, fontsize=fontsize, color=INK2, va="center")
        width = t.get_window_extent(renderer=renderer).width / fig_w_px
        x += sw + 0.008 + width + 0.03


def _save(fig, out_path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def _new_figure(height_in: float):
    fig = plt.figure(figsize=(WIDTH_IN, height_in), dpi=DPI)
    fig.canvas.draw()   # 렌더러를 미리 만들어 글자 폭 측정을 가능하게 한다
    return fig


# ---------------------------------------------------------------- 그림 1

def plot_linkage_funnel(total: int, certified_firm: int, certified_item: int,
                        by_type: pd.DataFrame, out_path) -> None:
    """그림 1. 업체 단위 '인증업체 회수'와 품목 단위 '인증 품목 회수'의 차이.

    by_type: 품목유형, 인증업체회수, 인증품목회수 열을 가진 표.
    """
    outside = certified_firm - certified_item
    uncertified = total - certified_firm

    fig = _new_figure(3.9)
    header(fig, f"'인증업체 회수' {certified_firm}건 중 {outside}건"
                f"({outside / certified_firm:.1%})은 HACCP 인증 품목이 아니었다",
           "회수 품목명을 해당 업체의 인증 품목과 대조한 결과 (2024.1~2026.9 회수 290건)")

    # (가) 전체 구성 막대 ------------------------------------------------
    ax = fig.add_axes([0.035, 0.625, 0.93, 0.15])
    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    h = bar_height(ax, 0.5)
    spans = stacked_hbar(ax, 0, [certified_item, outside, uncertified],
                         [BLUE, GRAY_MID, GRAY_LIGHT], h)
    # 긴 라벨이 안 들어가면 짧은 라벨로, 그것도 안 되면 생략 (값은 괄호 설명에 있음)
    labels = [([f"인증 품목 회수 {certified_item}건", f"{certified_item}건"], SURFACE),
              ([f"품목 밖 {outside}건", f"{outside}건"], SURFACE),
              ([f"인증 없는 업체 {uncertified}건", f"{uncertified}건"], INK2)]
    for (start, end), (candidates, color) in zip(spans, labels):
        for text in candidates:
            if text_fits(ax, text, end - start, 7.5):
                ax.text((start + end) / 2, 0, text, ha="center", va="center",
                        fontsize=7.5, color=color, zorder=4, fontweight="bold")
                break
    # 위쪽 괄호: 업체 기준 / 아래쪽 괄호: 품목 기준. 설명은 괄호 왼쪽 끝에 맞춘다
    # (가운데 정렬하면 괄호보다 긴 설명이 그림 밖으로 잘린다).
    def bracket(x0, x1, y, text, above):
        tick = 0.07 if above else -0.07
        ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK2, lw=0.7,
                clip_on=False, solid_capstyle="butt")
        ax.text(x0, y + (0.08 if above else -0.08), text,
                ha="left", va="bottom" if above else "top", fontsize=7.5, color=INK,
                clip_on=False)
    bracket(0, certified_firm, 0.5, f"업체명 기준 '인증업체' 회수 {certified_firm}건 "
            f"(전체의 {certified_firm / total:.1%})", above=True)
    bracket(0, certified_item, -0.5, f"실제 HACCP 인증 품목의 회수 {certified_item}건 "
            f"(전체의 {certified_item / total:.1%})", above=False)

    # (나) 품목유형별 ----------------------------------------------------
    t = by_type.copy()
    major = ["가공식품", "건강기능식품", "축산물", "농산물"]
    rest = t[~t["품목유형"].isin(major)]
    t = t[t["품목유형"].isin(major)]
    if len(rest):
        t = pd.concat([t, pd.DataFrame([{
            "품목유형": "기타", "인증업체회수": rest["인증업체회수"].sum(),
            "인증품목회수": rest["인증품목회수"].sum()}])])
    t = t.sort_values("인증업체회수", ascending=True).reset_index(drop=True)

    fig.text(0.035, 0.475, "품목유형별 '인증업체 회수'의 구성", fontsize=8.5,
             fontweight="bold", color=INK, va="center")
    legend_row(fig, 0.56, 0.475, [(BLUE, "인증 품목의 회수"), (GRAY_MID, "인증 품목 밖 제품의 회수")])

    ax2 = fig.add_axes([0.17, 0.12, 0.66, 0.31])
    xmax = t["인증업체회수"].max()
    ax2.set_xlim(0, xmax * 1.02)
    ax2.set_ylim(-0.6, len(t) - 0.4)
    hairline_axis(ax2, "x")
    h2 = bar_height(ax2, 0.62)
    for i, row in t.iterrows():
        inside = row["인증품목회수"]
        out_ = row["인증업체회수"] - inside
        stacked_hbar(ax2, i, [inside, out_], [BLUE, GRAY_MID], h2)
        note = f"인증 품목 {inside} / {row['인증업체회수']}건"
        ax2.text(row["인증업체회수"] + xmax * 0.015, i, note, va="center",
                 fontsize=7.5, color=INK, clip_on=False,
                 fontweight="bold" if inside == 0 else "normal")
    ax2.set_yticks(range(len(t)))
    ax2.set_yticklabels(t["품목유형"], fontsize=8)
    # x축 이름은 두지 않는다: 모든 막대 끝에 건수를 직접 적었고, 소제목이 단위를 말한다.

    footer(fig, "자료: 한국식품안전관리인증원 HACCP 인증업체 정보, 식품의약품안전처 회수·판매중지 정보(I0490). "
                "업체명 정규화 매칭 → 소재 시도 대조 → 인증 품목명 대조.")
    _save(fig, out_path)


# ---------------------------------------------------------------- 그림 2

SPEC_SHORT = {
    "Poisson (보정 없음)": "Poisson (과대산포 무시)",
    "Poisson (준포아송)": "준포아송",
    "Poisson (군집-강건, 시도)": "Poisson + 시도 군집 보정",
    "NegBin (alpha 추정)": "음이항",
    "NegBin (alpha 추정 + 군집-강건)": "음이항 + 시도 군집 보정",
    "Poisson (준포아송, 1년 시차)": "준포아송, 1년 시차",
}


def plot_why_undetermined(panel: pd.DataFrame, spec: pd.DataFrame, out_path) -> None:
    """그림 2. 인증 확대 효과가 판정 불가인 두 가지 이유.

    (가) 모든 시도가 매년 증가 → 비교할 대조군 없음
    (나) 지역 군집을 보정하면 신뢰구간이 0을 포함
    """
    growth = panel.dropna(subset=["haccp_growth_rate"]).copy()
    growth["pct"] = growth["haccp_growth_rate"] * 100
    n_cells = len(growth)
    n_nonpos = int((growth["pct"] <= 0).sum())
    lo = growth["pct"].min()

    fig = _new_figure(4.3)
    header(fig, "인증 확대의 효과는 지역 비교로 판정할 수 없다",
           "모든 시도가 매년 함께 늘어 대조군이 없고, 지역 군집을 보정하면 연관이 통계적으로 유의하지 않다")
    top = 0.235 + 0.52
    fig.text(0.035, top + 0.07, f"(가) 시도×연도 {n_cells}칸 중 인증업체가 줄어든 칸: {n_nonpos}칸",
             fontsize=8, color=INK, fontweight="bold", va="center")
    fig.text(0.53, top + 0.07, "(나) 모형 설정별 추정 결과",
             fontsize=8, color=INK, fontweight="bold", va="center")

    # (가) 증가율 점 분포 ------------------------------------------------
    ax = fig.add_axes([0.085, 0.235, 0.37, 0.52])
    years = sorted(growth["year"].unique())
    ypos = {y: i for i, y in enumerate(reversed(years))}
    # 같은 연도의 16개 점이 한 줄에 겹치지 않도록 시도마다 고정된 세로 오프셋을 준다.
    sidos = sorted(growth["sido"].unique())
    offset = dict(zip(sidos, np.linspace(-0.24, 0.24, len(sidos))))
    xmax = np.ceil(growth["pct"].max() / 20) * 20
    ax.set_xlim(-20, xmax)
    ax.set_ylim(-0.7, len(years) - 0.3)
    hairline_axis(ax, "x")
    ax.axvspan(-20, 0, color="#f4f3ef", zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=0.9, zorder=2)
    ax.text(2, len(years) - 0.3, "← 이 선 왼쪽이 '감소'", fontsize=6.3, color=MUTED,
            va="bottom", ha="left", clip_on=False)
    ax.scatter(growth["pct"], growth["year"].map(ypos) + growth["sido"].map(offset),
               s=9, color=BLUE, edgecolor=SURFACE, linewidth=0.45, zorder=3)
    min_row = growth.loc[growth["pct"].idxmin()]
    min_y = ypos[min_row["year"]] + offset[min_row["sido"]]
    ax.annotate(f"최저 +{lo:.1f}% ({min_row['sido']}, {int(min_row['year'])})",
                (min_row["pct"], min_y), xytext=(xmax * 0.42, ypos[min_row["year"]] + 1.4),
                fontsize=6.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=2))
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([str(y) if y % 2 == 1 else "" for y in ypos.keys()], fontsize=6.5)
    ax.set_xlabel("전년 대비 인증업체 수 증가율 (%)", fontsize=7)

    # (나) 6개 설정 계수 비교 ---------------------------------------------
    ax2 = fig.add_axes([0.695, 0.235, 0.175, 0.52])
    s = spec.reset_index(drop=True)
    n = len(s)
    ax2.set_ylim(-0.7, n - 0.3)
    lo_all, hi_all = s["ci_low"].min(), s["ci_high"].max()
    pad = (hi_all - lo_all) * 0.08
    ax2.set_xlim(lo_all - pad, max(hi_all, 0) + pad)
    hairline_axis(ax2, "x")
    ax2.axvline(0, color=INK2, lw=0.9, zorder=2)
    for i, row in s.iterrows():
        y = n - 1 - i
        clustered = "군집" in row["spec"]
        color = BLUE if clustered else GRAY_MID
        ax2.plot([row["ci_low"], row["ci_high"]], [y, y], color=color, lw=2,
                 solid_capstyle="round", zorder=3)
        ax2.scatter([row["coef"]], [y], s=22, color=color, edgecolor=SURFACE,
                    linewidth=0.8, zorder=4)
        p = row["pvalue"]
        ptxt = "p<0.001" if p < 0.001 else f"p={p:.3f}"
        y_fig = ax2.transData.transform((0, y))[1] / fig.dpi / fig.get_figheight()
        fig.text(0.885, y_fig, ptxt, fontsize=7, va="center", color=INK,
                 fontweight="bold" if clustered else "normal")
    ax2.set_yticks([n - 1 - i for i in range(n)])
    ax2.set_yticklabels([SPEC_SHORT.get(sp, sp) for sp in s["spec"]], fontsize=6.8)
    ax2.set_xlabel("계수와 95% 신뢰구간 (0 = 연관 없음)", fontsize=7)
    legend_row(fig, 0.53, 0.085, [(BLUE, "시도 군집 보정 (군집 16개, t분포)"),
                                  (GRAY_MID, "군집 미보정")], fontsize=6.8)

    footer(fig, "자료: HACCP 인증업체 정보, 식중독 발생지역별 정보(I2848). 시도·연도 2원 고정효과, "
                "설명변수 log(1+인증업체 수), 종속변수 식중독 환자 수.")
    _save(fig, out_path)


# ---------------------------------------------------------------- 그림 3

def plot_hazard_to_ccp(scope_hazard: pd.DataFrame, ccp: pd.DataFrame, out_path) -> None:
    """그림 3. 인증 품목 회수의 위해요소와, 각 위해요소가 가리키는 우선 점검 지점.

    scope_hazard: 행=품목유형(가공식품, 축산물), 열=위해요소(한글)
    ccp: 위해요소, 우선 점검 관리지점
    """
    hz = scope_hazard.drop(columns=["합계"], errors="ignore")
    totals = hz.sum(axis=0).sort_values(ascending=True)
    totals = totals[totals > 0]
    order = list(totals.index)
    n_total = int(totals.sum())
    top = order[-1]

    notes = []
    for product in hz.index:
        row = hz.loc[product]
        # 한 위해요소에 70% 이상 쏠린 품목만 부제에 적는다 (고르게 섞인 품목은 막대가 보여준다).
        if row.sum() > 0 and row.max() / row.sum() >= 0.7:
            notes.append(f"{product}은 {int(row.sum())}건 중 {int(row.max())}건이 {row.idxmax()}")
    fig = _new_figure(3.4)
    header(fig, f"인증 품목 회수 {n_total}건 중 {int(totals[top])}건이 {top} 위해 — "
                "회수 사유가 먼저 볼 점검 지점을 알려준다",
           "위해요소별 인증 품목 회수 건수와 우선 확인할 HACCP 관리 지점"
           + ("  ·  " + ", ".join(notes) if notes else ""))

    ax = fig.add_axes([0.13, 0.12, 0.30, 0.60])
    xmax = totals.max()
    ax.set_xlim(0, xmax * 1.02)
    ax.set_ylim(-0.6, len(order) - 0.4)
    hairline_axis(ax, "x")
    h = bar_height(ax, 0.6)
    products = list(hz.index)
    colors = [BLUE, ORANGE][:len(products)]
    for i, hazard in enumerate(order):
        vals = [int(hz.loc[p, hazard]) for p in products]
        spans = stacked_hbar(ax, i, vals, colors, h)
        ax.text(sum(vals) + xmax * 0.03, i, f"{sum(vals)}건 ({sum(vals) / n_total:.0%})",
                va="center", fontsize=7.5, color=INK, clip_on=False)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    # x축 이름 없음: 막대 끝에 건수와 비율을 직접 적었다.
    legend_row(fig, 0.13, 0.785, [(c, p) for c, p in zip(colors, products)], fontsize=7)

    # 오른쪽: 점검 지점 열 (막대 행에 정렬)
    lookup = dict(zip(ccp["위해요소"], ccp["우선 점검 관리지점"]))
    x_text = 0.60
    fig.text(x_text, 0.785, "우선 점검 관리 지점", fontsize=7.5, color=MUTED, va="center")
    for i, hazard in enumerate(order):
        y_fig = ax.transData.transform((0, i))[1] / fig.dpi / fig.get_figheight()
        fig.text(x_text - 0.03, y_fig, "→", fontsize=8, color=MUTED, va="center")
        items = [s.strip() for s in lookup.get(hazard, "").split(",")]
        fig.text(x_text, y_fig, "\n".join(items), fontsize=7, color=INK,
                 va="center", linespacing=1.2)
    footer(fig, "자료: 회수·판매중지 정보(I0490)와 HACCP 인증업체 정보를 품목 단위로 연계한 인증 품목 회수 "
                f"{n_total}건. 위해요소는 회수 사유 원문을 규칙 기반으로 분류.")
    _save(fig, out_path)


# ---------------------------------------------------------------- 그림 4

def _box(ax, x, y, w, h, text, kind="new", fontsize=7.2, bold_first=True):
    styles = {
        "new": dict(fc=BLUE_TINT, ec=BLUE, lw=1.0),
        "existing": dict(fc=SURFACE, ec=GRAY_MID, lw=0.9),
        "muted": dict(fc="#f4f3ef", ec="none", lw=0),
    }[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor=styles["fc"], edgecolor=styles["ec"],
                                linewidth=styles["lw"], zorder=2))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h / 2 + 1.6, lines[0], ha="center", va="center",
                fontsize=fontsize + 0.4, fontweight="bold", color=INK, zorder=3)
        ax.text(x + w / 2, y + h / 2 - 1.8, "\n".join(lines[1:]), ha="center", va="center",
                fontsize=fontsize - 0.6, color=INK2, zorder=3, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, color=INK, zorder=3,
                fontweight="bold" if bold_first else "normal")


def _arrow(ax, start, end, label=None, label_offset=(0, 0)):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7,
                                 color=INK2, lw=0.8, zorder=1,
                                 shrinkA=0, shrinkB=0))
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=6.5, color=INK2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"), zorder=4)


def plot_system_flow(example: dict, stats: dict, out_path) -> None:
    """그림 4. 제안 체계의 흐름과 실제 회수 1건의 적용 예.

    example: 회수등록일, 품목, 회수사유, 인증번호, 위해요소, 점검지점
    stats: 인증업체회수, 인증품목회수, 품목밖비율
    """
    fig = _new_figure(5.3)
    header(fig, "회수가 등록되면 인증번호와 점검 지점이 자동으로 정해지는 사후관리 체계",
           "파란 상자는 새로 제안하는 요소, 회색 상자는 현행 제도·데이터. "
           "오른쪽은 실제 회수 1건을 공개 데이터로 처리한 결과")

    ax = fig.add_axes([0.02, 0.07, 0.96, 0.78])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 72)
    ax.axis("off")

    # 원천 데이터
    _box(ax, 1, 58, 27, 12, "식약처 회수·판매중지 정보\n인허가번호 · 품목명 · 회수사유", "existing")
    _box(ax, 33, 58, 27, 12, "인증원 HACCP 인증 정보\n인증번호 · 인증 품목 · 소재지", "existing")
    ax.add_patch(FancyBboxPatch((38.5, 54.2), 16, 4.6, boxstyle="round,pad=0,rounding_size=1",
                                facecolor=BLUE, edgecolor="none", zorder=3))
    ax.text(46.5, 56.5, "+ 인허가번호 공개 (신설)", ha="center", va="center",
            fontsize=6.6, color=SURFACE, fontweight="bold", zorder=4)

    # 처리 단계
    cx, w = 11, 38
    _box(ax, cx, 42, w, 8.5, "① 품목 단위 자동 연계 (일 1회)\n인허가번호 + 품목명으로 조인", "new")
    _arrow(ax, (14.5, 58), (20, 50.5))
    _box(ax, cx, 29, w, 8.5, "② 인증 품목의 회수인가?\n회수 품목이 해당 업체의 인증 품목과 일치하는지", "new")
    _arrow(ax, (46.5, 54.2), (40, 50.5))
    _arrow(ax, (cx + w / 2, 42), (cx + w / 2, 37.5))
    _box(ax, cx, 16, w, 8.5, "③ 위해요소 분류 → 인증번호 + 우선 점검 지점\n회수 사유로 생물학적·화학적·물리적·표시 판정", "new")
    _arrow(ax, (cx + w / 2, 29), (cx + w / 2, 24.5), label="예", label_offset=(2.5, 0))
    _box(ax, cx, 3, w, 8.5, "④ 불시 현장평가·기술지원 배정\n현행 제도: 사건·사고 시 불시 현장평가 가능", "existing")
    _arrow(ax, (cx + w / 2, 16), (cx + w / 2, 11.5))

    # 아니오 분기와 결과 지표
    _box(ax, 54, 29, 13.5, 8.5,
         f"성과 집계에서 제외\n인증업체 회수의\n{stats['품목밖비율']:.1%}", "muted", fontsize=6.6)
    _arrow(ax, (cx + w, 33.25), (54, 33.25))
    ax.text((cx + w + 54) / 2, 34.2, "아니오", fontsize=6.5, color=INK2, ha="center", va="bottom")
    _box(ax, 54, 3, 13.5, 8.5, "⑤ 결과 지표 공표\n인증 품목 회수\n건수·유형", "new", fontsize=6.6)
    _arrow(ax, (cx + w, 7.25), (54, 7.25))

    # 적용 예 카드
    card_x, card_y, card_w, card_h = 68.5, 3, 30.5, 67
    ax.add_patch(FancyBboxPatch((card_x, card_y), card_w, card_h,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="#fafaf8", edgecolor=AXIS, linewidth=0.8, zorder=1))
    ax.text(card_x + 2, card_y + card_h - 3, f"적용 예 · {example['회수등록일']} 회수",
            fontsize=8, fontweight="bold", color=INK, va="center")
    rows = [
        ("회수 품목", example["품목"]),
        ("회수 사유", example["회수사유"]),
        ("① 연계된 인증번호", example["인증번호"]),
        ("② 판정", "인증 품목의 회수"),
        ("③ 위해요소", example["위해요소"]),
        ("③ 우선 점검 지점", example["점검지점"]),
        ("④ 조치", "불시 현장평가 대상 지정"),
    ]
    # 카드 폭에 맞춰 직접 줄을 나눈다 (matplotlib wrap은 축 경계 기준이라 카드를 넘친다).
    wrapped = [(k, "\n".join(textwrap.fill(line, CARD_WRAP_CHARS, break_long_words=False)
                              for line in str(v).split("\n"))) for k, v in rows]
    key_h, line_h, gap = 2.5, 2.75, 1.9
    y = card_y + card_h - 7.5
    need = sum(key_h + line_h * (v.count("\n") + 1) + gap for _, v in wrapped)
    if need > y - card_y:
        raise ValueError(f"적용 예 카드 내용이 카드 높이를 넘는다: {need:.1f} > {y - card_y:.1f}")
    for key, value in wrapped:
        ax.text(card_x + 2, y, key, fontsize=6.4, color=MUTED, va="top")
        ax.text(card_x + 2, y - key_h, value, fontsize=7.2, color=INK, va="top",
                fontweight="bold" if key.startswith("①") or key.startswith("③ 우선") else "normal",
                linespacing=1.2)
        y -= key_h + line_h * (value.count("\n") + 1) + gap
    footer(fig, f"공개 데이터 시연: 인증 품목 회수 {stats['인증품목회수']}건 전부에 대해 인증번호 특정. "
                "현재는 업체명 매칭으로 재구성했으며, 인허가번호가 공개되면 조인 한 번으로 대체된다.")
    _save(fig, out_path)
