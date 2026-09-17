"""HACCP·식중독·회수 데이터 전량 수집 오케스트레이터.

사용법: .venv/Scripts/python.exe scripts/collect_all.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data_collection import haccp_api, foodsafetykorea_api  # noqa: E402

HACCP_PATH = "data/raw/haccp/certifications.parquet"
FOOD_POISONING_PATH = "data/raw/foodsafety/food_poisoning.parquet"
RECALL_PATH = "data/raw/foodsafety/recalls.parquet"


def main() -> None:
    print("[1/3] HACCP 인증업체정보 수집 중...")
    haccp_df = haccp_api.fetch_all()
    haccp_api.save(haccp_df, HACCP_PATH)
    print(f"  -> {len(haccp_df)}건 저장: {HACCP_PATH}")

    print("[2/3] 식중독 발생지역별정보(I2848) 수집 중...")
    fp_df = foodsafetykorea_api.fetch_all("I2848")
    foodsafetykorea_api.save(fp_df, FOOD_POISONING_PATH)
    print(f"  -> {len(fp_df)}건 저장: {FOOD_POISONING_PATH}")

    print("[3/3] 회수·판매중지정보(I0490) 수집 중...")
    recall_df = foodsafetykorea_api.fetch_all("I0490")
    foodsafetykorea_api.save(recall_df, RECALL_PATH)
    print(f"  -> {len(recall_df)}건 저장: {RECALL_PATH}")


if __name__ == "__main__":
    main()
