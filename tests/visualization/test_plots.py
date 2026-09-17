import pandas as pd
from src.visualization.plots import plot_parallel_trends


def test_plot_parallel_trends_creates_file(tmp_path):
    panel = pd.DataFrame([
        {"sido": "서울", "year": 2020, "patients": 10, "treated": 0},
        {"sido": "서울", "year": 2021, "patients": 12, "treated": 1},
        {"sido": "부산", "year": 2020, "patients": 8, "treated": 0},
        {"sido": "부산", "year": 2021, "patients": 9, "treated": 0},
    ])
    out_path = tmp_path / "fig3_parallel_trends.png"
    plot_parallel_trends(panel, str(out_path))
    assert out_path.exists()
    assert out_path.stat().st_size > 0
