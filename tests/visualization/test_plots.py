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
