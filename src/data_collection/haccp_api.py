"""HACCP 인증업체정보 전량 수집 (data.go.kr B553748/CertCompanyListService2).

정찰(2026-09-16)로 확인된 사양:
- numOfRows 최대 100 (초과 시 LIMITED_OF_DATA_EXCEEDS_ERROR)
- 응답 구조: {"body": {"items": [{"item": {...}}, ...], "totalCount": N}}

전체 수집은 약 41,091건 / 100건 = 약 411회 요청이 필요하고, 이 API가
과도한 연속 요청 시 행/타임아웃을 일으키는 것이 경험적으로 관측되어
페이지 사이에 짧은 지연(PAGE_DELAY_SECONDS)을 둔다.
"""
import time
from pathlib import Path

import pandas as pd

from config import DATA_GO_KR_API_KEY
from src.data_collection.http_client import get_json_with_retry

BASE_URL = "http://apis.data.go.kr/B553748/CertCompanyListService2/getCertCompanyListService2"
PAGE_SIZE = 100
PAGE_DELAY_SECONDS = 0.2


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
        time.sleep(PAGE_DELAY_SECONDS)
        try:
            payload = fetch_page(page, api_key)
            records.extend(_extract_items(payload))
        except Exception:
            # 411회에 달하는 장시간 수집 도중 일부 페이지에서 실패하면
            # 지금까지 모은 레코드 수를 최소한 로그로 남기고 재발생시킨다.
            # (전체 증분 저장/재개 기능은 이 수정 범위를 벗어나는 더 큰
            # 설계 변경이라 이번에는 다루지 않는다.)
            print(f"수집 중단: {len(records)}건 확보한 상태에서 페이지 {page} 요청 실패")
            raise
    df = pd.DataFrame(records)
    if len(df) != total_count:
        raise ValueError(f"수집건수 불일치: {len(df)} != {total_count}")
    return df


def save(df: pd.DataFrame, path: str = "data/raw/haccp/certifications.parquet") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
