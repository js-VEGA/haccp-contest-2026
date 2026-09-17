"""API 호출 공통 재시도 로직."""
import time
import requests


class ApiError(Exception):
    """재시도를 다 써도 요청이 실패했을 때 발생."""


def get_json_with_retry(url, params=None, max_retries=3, backoff=2.0, timeout=15):
    """GET 요청 후 JSON을 반환한다. 네트워크 오류 시 지수적으로 대기하며 재시도."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:  # noqa: BLE001 - 재시도 대상 폭넓게 잡음
            last_exc = e
            if attempt < max_retries - 1:
                time.sleep(backoff * (attempt + 1))
    raise ApiError(f"요청 실패 (최대 {max_retries}회 재시도 초과): {url}") from last_exc
