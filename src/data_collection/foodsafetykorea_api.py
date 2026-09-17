"""식품안전나라 오픈API 공용 수집기.

I2848(식중독 발생지역별정보), I0490(회수·판매중지정보) 둘 다 동일한
응답구조 {"<서비스ID>": {"total_count", "row", "RESULT"}} 와 인덱스 기반
페이지네이션(/json/{시작}/{끝})을 쓴다 (정찰로 확인, 최대 1000건/요청).

주의: 이 API는 09시~19시(KST) 사이에는 서비스가 제한된다. 정찰 캡처
(data/interim/recon/03_recall_sample.json)에서 확인된 실제 응답:
{"RESULT": {"CODE": "ERROR-503", "MSG": "09시~19시에는 서비스가 제한됩니다..."}}.
실제 수집 스크립트를 돌릴 때는 이 시간대를 피하거나, ERROR-503으로
실패하면 재시도 시각을 조정해야 한다.
"""
from pathlib import Path

import pandas as pd

from config import FOODSAFETYKOREA_API_KEY
from src.data_collection.http_client import get_json_with_retry

CHUNK_SIZE = 1000
_OK_CODES = {"INFO-000"}


def fetch_chunk(service_id: str, start: int, end: int, api_key: str = None) -> dict:
    api_key = api_key or FOODSAFETYKOREA_API_KEY
    url = f"http://openapi.foodsafetykorea.go.kr/api/{api_key}/{service_id}/json/{start}/{end}"
    return get_json_with_retry(url)


def _unwrap(payload: dict, service_id: str) -> dict:
    """공통 응답 언랩 + RESULT.CODE 검증.

    최초 probe 호출뿐 아니라 페이지네이션 루프의 매 청크마다 이 함수를
    거치므로, 장시간 수집 중 서비스 시간대 제한(09~19시 ERROR-503 등)이나
    일시적 오류로 특정 청크가 실패하면 여기서 즉시 RuntimeError로 드러난다.
    이걸 체크하지 않으면 chunk_body.get("row", [])가 조용히 빈 리스트를
    반환하고, 한참 뒤 총건수 불일치로만 (원인을 알 수 없는 채) 실패한다.
    """
    if service_id not in payload:
        raise RuntimeError(f"{service_id} 응답 구조 이상: {payload}")
    body = payload[service_id]
    result = body.get("RESULT", {})
    if result.get("CODE") not in _OK_CODES:
        raise RuntimeError(f"{service_id} API 오류 [{result.get('CODE')}]: {result.get('MSG')}")
    return body


def fetch_all(service_id: str, api_key: str = None) -> pd.DataFrame:
    first = fetch_chunk(service_id, 1, 1, api_key)
    body = _unwrap(first, service_id)

    total_count = int(body["total_count"])
    records = []
    start = 1
    while start <= total_count:
        end = min(start + CHUNK_SIZE - 1, total_count)
        chunk_payload = fetch_chunk(service_id, start, end, api_key)
        chunk_body = _unwrap(chunk_payload, service_id)
        records.extend(chunk_body.get("row", []))
        start = end + 1

    df = pd.DataFrame(records)
    if len(df) != total_count:
        raise ValueError(f"{service_id} 수집건수 불일치: {len(df)} != {total_count}")
    return df


def save(df: pd.DataFrame, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
