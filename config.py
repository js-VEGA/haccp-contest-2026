import os
from dotenv import load_dotenv

load_dotenv()

DATA_GO_KR_API_KEY = os.getenv("DATA_GO_KR_API_KEY", "")
FOODSAFETYKOREA_API_KEY = os.getenv("FOODSAFETYKOREA_API_KEY", "")
KMA_API_KEY = os.getenv("KMA_API_KEY", "")

# 분석 기간
YEAR_START = 2018
YEAR_END = 2025

# 분석 단위 (정찰 결과에 따라 조정될 수 있음: "business" | "sigungu" | "sido")
PANEL_UNIT = "business"
