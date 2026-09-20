import pandas as pd
from src.visualization.plots import plot_certification_density_trends


def test_plot_certification_density_trends_creates_file(tmp_path):
    panel = pd.DataFrame([
        {"sido": "서울", "year": 2020, "patients": 10, "haccp_count": 200},
        {"sido": "서울", "year": 2021, "patients": 12, "haccp_count": 220},
        {"sido": "부산", "year": 2020, "patients": 8, "haccp_count": 50},
        {"sido": "부산", "year": 2021, "patients": 9, "haccp_count": 55},
    ])
    out_path = tmp_path / "fig3_haccp_density_trends.png"
    plot_certification_density_trends(panel, str(out_path))
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_plot_grade_by_certification_creates_file(tmp_path):
    from src.visualization.plots import plot_grade_by_certification
    table = pd.DataFrame({
        "grade": ["1등급", "2등급", "3등급"],
        "uncertified": [47, 35, 80],
        "certified": [21, 24, 82],
        "certified_rate": [0.309, 0.407, 0.506],
    })
    out_path = tmp_path / "fig4_grade_by_cert.png"
    plot_grade_by_certification(table, str(out_path))
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_plot_grade_by_certification_with_controlled_footnote_creates_file(tmp_path):
    # I6: the figure must be able to carry the product-type-controlled result
    # as a caveat so it can't be lifted into a document without it.
    from src.visualization.plots import plot_grade_by_certification
    table = pd.DataFrame({
        "grade": ["1등급", "2등급", "3등급"],
        "uncertified": [47, 35, 80],
        "certified": [21, 24, 82],
        "certified_rate": [0.309, 0.407, 0.506],
    })
    ordinal_controlled = {
        "coef": 0.4011, "ci_low": -0.0961, "ci_high": 0.8983,
        "pvalue": 0.1139, "odds_ratio": 1.4935, "n": 289,
    }
    out_path = tmp_path / "fig4_grade_by_cert.png"
    plot_grade_by_certification(table, str(out_path), ordinal_controlled=ordinal_controlled)
    assert out_path.exists()
    assert out_path.stat().st_size > 0
