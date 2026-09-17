"""HACCP 인증업체정보 전량 수집 (data.go.kr B553748/CertCompanyListService2).

정찰(2026-09-16)로 확인된 사양:
- numOfRows 최대 100 (초과 시 LIMITED_OF_DATA_EXCEEDS_ERROR)
- 응답 구조: {"body": {"items": [{"item": {...}}, ...], "totalCount": N}}
"""
from pathlib import Path

import pandas as pd

from config import DATA_GO_KR_API_KEY
from src.data_collection.http_client import get_json_with_retry

BASE_URL = "http://apis.data.go.kr/B553748/CertCompanyListService2/getCertCompanyListService2"
PAGE_SIZE = 100


def fetch_page(page_no: int, api_key: str = None) -> dict:
    api_key = api_key or DATA_GO_KR_API_KEY
    params = {
        "ServiceKey": api_key,
        "returnType": "json",
        "pageNo": str(page_no),
        "numOfRows": str(PAGE_SIZE),
    }
    return get_json_with_retry(BASE_URL, params=params)


def _extract_items(payload: dict) -> list:
    body = payload.get("body")
    if body is None:
        raise RuntimeError(f"HACCP API 오류 응답: {payload.get('header')}")
    raw_items = body.get("items", [])
    return [it["item"] if "item" in it else it for it in raw_items]


def fetch_all(api_key: str = None) -> pd.DataFrame:
    first = fetch_page(1, api_key)
    total_count = int(first["body"]["totalCount"])
    records = _extract_items(first)
    total_pages = (total_count + PAGE_SIZE - 1) // PAGE_SIZE
    for page in range(2, total_pages + 1):
        payload = fetch_page(page, api_key)
        records.extend(_extract_items(payload))
    df = pd.DataFrame(records)
    assert len(df) == total_count, f"수집건수 불일치: {len(df)} != {total_count}"
    return df


def save(df: pd.DataFrame, path: str = "data/raw/haccp/certifications.parquet") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
