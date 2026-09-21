import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.visualization import submission_figures as sf


def _png_ok(path):
    assert path.exists()
    assert path.stat().st_size > 10_000   # 빈 캔버스가 아니라 실제로 그려졌는지


def test_px_to_data_scales_with_axis_limits():
    fig = plt.figure(figsize=(4, 2), dpi=sf.DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    dx, dy = sf.px_to_data(ax, 4, 4)
    # 4 screen px -> 12.5 print px at 300 dpi; axis spans 1200 x 600 print px.
    assert dx == pytest.approx(100 * 12.5 / 1200)
    assert dy == pytest.approx(1 * 12.5 / 600)
    plt.close(fig)


def test_stacked_hbar_leaves_gap_between_segments():
    fig = plt.figure(figsize=(4, 2), dpi=sf.DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, 1)
    spans = sf.stacked_hbar(ax, 0, [30, 0, 70], ["#000", "#111", "#222"], 0.5)
    gap, _ = sf.px_to_data(ax, sf.GAP_PX, 0)
    assert spans[0][0] == 0                      # first segment starts on the baseline
    assert spans[2][0] - spans[0][1] == pytest.approx(gap)   # zero-width middle skipped
    assert spans[2][1] == pytest.approx(100)     # last segment ends at the total
    plt.close(fig)


def test_linkage_funnel_renders(tmp_path):
    by_type = pd.DataFrame({"품목유형": ["가공식품", "건강기능식품", "축산물", "수산물"],
                            "인증업체회수": [81, 21, 13, 1], "인증품목회수": [67, 0, 13, 0]})
    out = tmp_path / "f1.png"
    sf.plot_linkage_funnel(290, 116, 80, by_type, out)
    _png_ok(out)


def test_why_undetermined_renders(tmp_path):
    panel = pd.DataFrame({"sido": ["서울", "부산"] * 3, "year": [2011, 2011, 2012, 2012, 2013, 2013],
                          "haccp_growth_rate": [0.2, 0.3, 0.1, 0.4, 0.06, 0.2]})
    spec = pd.DataFrame({"spec": ["Poisson (보정 없음)", "Poisson (군집-강건, 시도)"],
                         "coef": [-0.5, -0.5], "ci_low": [-0.6, -1.1], "ci_high": [-0.4, 0.01],
                         "pvalue": [1e-9, 0.052]})
    out = tmp_path / "f2.png"
    sf.plot_why_undetermined(panel, spec, out)
    _png_ok(out)


def test_hazard_to_ccp_renders(tmp_path):
    hz = pd.DataFrame({"생물학적": [29, 11], "화학적": [19, 1], "물리적": [5, 0]},
                      index=["가공식품", "축산물"])
    ccp = pd.DataFrame({"위해요소": ["생물학적", "화학적", "물리적"],
                        "우선 점검 관리지점": ["가열, 냉각", "원료", "금속검출기"]})
    out = tmp_path / "f3.png"
    sf.plot_hazard_to_ccp(hz, ccp, out)
    _png_ok(out)


def _example(**overrides):
    example = {"회수등록일": "2026.9.18", "품목": "고춧가루", "회수사유": "금속성이물 기준 규격 부적합",
               "인증번호": "2011-6-8096", "위해요소": "물리적 위해",
               "점검지점": "금속검출기·X-ray 검교정 및 통과시험 기록\n이물 선별 공정"}
    example.update(overrides)
    return example


def test_system_flow_renders(tmp_path):
    out = tmp_path / "f4.png"
    sf.plot_system_flow(_example(), {"인증업체회수": 128, "인증품목회수": 80, "품목밖비율": 0.375}, out)
    _png_ok(out)


def test_system_flow_refuses_card_overflow(tmp_path):
    # A card that silently spills past its border is exactly the defect the first
    # render had; it must fail loudly instead.
    long_text = "\n".join(["아주 긴 점검 지점 설명 문장입니다"] * 12)
    with pytest.raises(ValueError, match="카드 높이"):
        sf.plot_system_flow(_example(점검지점=long_text),
                            {"인증업체회수": 128, "인증품목회수": 80, "품목밖비율": 0.375},
                            tmp_path / "f4.png")
