# Stage 1 데이터 수집·패널·분석 구현계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** HACCP·식중독·회수 데이터를 API로 전량 수집하고, 시도×연도 패널(Stage 1-A)과
업체명 조인 기반 매칭 테이블(Stage 1-B)을 구축한 뒤, Poisson/NegBin DiD 추정과
대표성 비교 리포트까지 코드로 완결한다.

**Architecture:** `src/data_collection`(API 수집) → `src/preprocessing`(정제·패널·조인)
→ `src/analysis`(추정·리포트) 3계층. 각 모듈은 순수 함수로 작성해 단위테스트하고,
`scripts/`의 얇은 orchestrator가 실제 API 호출과 파일 I/O를 수행한다.

**Tech Stack:** Python 3.12, pandas/numpy/pyarrow, statsmodels(GLM 서브모듈만),
scikit-learn(미사용시 생략 가능), matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-09-16-haccp-causal-analysis-design.md`

## Global Constraints

- Python 3.12 venv(`.venv`)를 사용한다. 3.14는 pandas/scipy 네이티브 확장이
  "DLL load failed"로 깨지는 것을 확인했다 — 반드시 3.12를 쓸 것.
- 패키지 버전은 `requirements.txt`에 고정된 값(pandas==2.2.3, numpy==2.2.6,
  scipy==1.14.1, statsmodels==0.15.0, linearmodels==7.0, pyarrow==25.0.1 등)을
  그대로 쓴다. 임의로 최신화하지 않는다.
- **`import statsmodels.api as sm` 로 통째로 임포트하지 않는다.** 이 환경에서
  `statsmodels.tsa.statespace`의 Cython 확장이 깨져 있어 `sm.GLM` 등 필요한
  것만 써도 즉시 ImportError가 난다. 항상 서브모듈을 직접 임포트한다:
  `from statsmodels.genmod.generalized_linear_model import GLM`,
  `from statsmodels.genmod.families import Poisson, NegativeBinomial`.
- API 키는 `config.py`의 `DATA_GO_KR_API_KEY`, `FOODSAFETYKOREA_API_KEY`를 통해서만
  읽는다 (`.env`에서 로드됨). 코드에 키를 하드코딩하지 않는다.
- HACCP API(`CertCompanyListService2`)는 `numOfRows` 최대 100 — 초과 시
  `LIMITED_OF_DATA_EXCEEDS_ERROR`.
- foodsafetykorea API(`I2848`, `I0490`)는 `/json/{시작}/{끝}` 인덱스 방식이며,
  한 번에 최대 1000건 범위 조회가 확인됨(정찰 시 1~2806 범위를 1000건씩
  나눠 성공).
- 원본 데이터는 `data/raw/`, 가공 데이터는 `data/processed/`, 산출 리포트는
  `outputs/report/`에 저장한다 (모두 `.gitignore`에 이미 등록됨).
- **범위 밖(이 계획에 포함하지 않음)**: 전국일반음식점/기상/인구통계 3종은
  아직 파일을 확보하지 못했다 (설계문서 3절). 이 계획의 처치변수는 인증률
  대신 **인증업체수의 전년대비 증가율**을 프록시로 쓴다. 분모 데이터 확보 후
  정식 인증률로 교체하는 것은 별도 후속 계획으로 다룬다.
- 기획서(hwpx) 작성 자체는 이 계획의 범위가 아니다 (수작업).

---

## Task 1: 시도명 정규화 유틸리티

**Files:**
- Create: `src/preprocessing/region_codes.py`
- Test: `tests/preprocessing/test_region_codes.py`

**Interfaces:**
- Produces: `STANDARD_SIDO: list[str]` (16개 표준 시도 코드),
  `normalize_sido(raw: str | None) -> str | None`

세 데이터 소스가 시도를 다르게 표기한다 — HACCP(`area1`)은 "충청북도" 같은
정식명칭, 식중독(`OCCRNC_AREA`)은 "충북" 같은 약칭이면서 **전남과 광주를
"전남광주"로 합쳐서만** 제공(정찰로 확인됨 — 개별 "전남"/"광주" 행이 없음),
회수(`ADDR`)는 "충청남도 청양군"처럼 정식명칭+시군구가 붙은 주소 문자열이다.
세 소스를 조인하려면 전남·광주를 합친 **16개 표준 단위**로 통일해야 한다.

- [ ] **Step 1: Write the failing test**

```python
# tests/preprocessing/test_region_codes.py
from src.preprocessing.region_codes import normalize_sido, STANDARD_SIDO


def test_standard_sido_has_16_units_with_jeonnam_gwangju_merged():
    assert len(STANDARD_SIDO) == 16
    assert "전남광주" in STANDARD_SIDO
    assert "전남" not in STANDARD_SIDO
    assert "광주" not in STANDARD_SIDO


def test_normalize_sido_handles_full_names():
    assert normalize_sido("충청북도") == "충북"
    assert normalize_sido("서울특별시") == "서울"
    assert normalize_sido("경기도") == "경기"


def test_normalize_sido_merges_jeonnam_and_gwangju():
    assert normalize_sido("전라남도") == "전남광주"
    assert normalize_sido("광주광역시") == "전남광주"
    assert normalize_sido("전남광주") == "전남광주"
    assert normalize_sido("전남") == "전남광주"
    assert normalize_sido("광주") == "전남광주"


def test_normalize_sido_handles_address_strings_with_sigungu_suffix():
    assert normalize_sido("충청남도 청양군") == "충남"
    assert normalize_sido("대구광역시 달성군") == "대구"


def test_normalize_sido_returns_none_for_unknown_or_missing():
    assert normalize_sido("불명") is None
    assert normalize_sido("") is None
    assert normalize_sido(None) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_region_codes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.preprocessing.region_codes'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/preprocessing/region_codes.py
"""시도명 표기를 16개 표준 코드로 정규화한다.

각 데이터 소스가 서로 다른 시도 표기를 쓴다:
- HACCP(area1): "충청북도" 같은 정식 명칭
- 식중독(OCCRNC_AREA): "충북" 같은 약칭. 전남·광주는 "전남광주"로만 합쳐서
  제공되고 개별 "전남"/"광주" 행은 없음(정찰로 확인).
- 회수(ADDR): "충청남도 청양군" 처럼 정식 명칭 뒤에 시군구가 붙은 주소 문자열.

세 소스를 조인 가능하게 하려고 전남·광주를 합친 16개 단위로 통일한다.
"""

STANDARD_SIDO = [
    "서울", "부산", "대구", "인천", "대전", "울산", "세종",
    "경기", "강원", "충북", "충남", "전북", "경북", "경남", "제주",
    "전남광주",
]

_NAME_MAP = {
    # 정식명칭 -> 표준코드
    "서울특별시": "서울",
    "부산광역시": "부산",
    "대구광역시": "대구",
    "인천광역시": "인천",
    "대전광역시": "대전",
    "울산광역시": "울산",
    "세종특별자치시": "세종",
    "경기도": "경기",
    "강원도": "강원",
    "강원특별자치도": "강원",
    "충청북도": "충북",
    "충청남도": "충남",
    "전라북도": "전북",
    "전북특별자치도": "전북",
    "경상북도": "경북",
    "경상남도": "경남",
    "제주도": "제주",
    "제주특별자치도": "제주",
    # 전남·광주 통합
    "전라남도": "전남광주",
    "광주광역시": "전남광주",
    "전남": "전남광주",
    "광주": "전남광주",
    "전남광주": "전남광주",
    "전남광주통합특별시": "전남광주",  # 정찰 시 HACCP 데이터에서 발견된 표기
}
# 이미 표준코드인 값(약칭)은 그대로 인정
_NAME_MAP.update({s: s for s in STANDARD_SIDO})


def normalize_sido(raw):
    """임의의 시도 표기(정식명칭/약칭/주소 문자열)를 16개 표준코드로 변환한다.

    매칭 실패 시(예: "불명", 빈 문자열, None) None을 반환한다.
    """
    if not raw:
        return None
    raw = raw.strip()
    if raw in _NAME_MAP:
        return _NAME_MAP[raw]
    first_token = raw.split()[0] if raw.split() else ""
    return _NAME_MAP.get(first_token)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_region_codes.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/preprocessing/region_codes.py tests/preprocessing/test_region_codes.py
git commit -m "feat: 시도명 정규화 유틸리티 추가 (전남광주 통합 16개 단위)"
```

---

## Task 2: 공통 HTTP 재시도 클라이언트

**Files:**
- Create: `src/data_collection/http_client.py`
- Test: `tests/data_collection/test_http_client.py`

**Interfaces:**
- Produces: `get_json_with_retry(url, params=None, max_retries=3, backoff=2.0, timeout=15) -> dict`,
  `ApiError(Exception)`

- [ ] **Step 1: Write the failing test**

```python
# tests/data_collection/test_http_client.py
from unittest.mock import patch, MagicMock
import pytest
from src.data_collection.http_client import get_json_with_retry, ApiError


def _ok_response(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return resp


def test_get_json_with_retry_returns_json_on_success():
    with patch("src.data_collection.http_client.requests.get", return_value=_ok_response({"a": 1})):
        result = get_json_with_retry("http://example.com")
    assert result == {"a": 1}


def test_get_json_with_retry_retries_then_succeeds():
    with patch("src.data_collection.http_client.requests.get") as mock_get, \
         patch("src.data_collection.http_client.time.sleep") as mock_sleep:
        mock_get.side_effect = [ConnectionError("boom"), _ok_response({"a": 2})]
        result = get_json_with_retry("http://example.com", max_retries=3)
    assert result == {"a": 2}
    assert mock_get.call_count == 2
    assert mock_sleep.call_count == 1


def test_get_json_with_retry_raises_apierror_after_exhausting_retries():
    with patch("src.data_collection.http_client.requests.get", side_effect=ConnectionError("boom")), \
         patch("src.data_collection.http_client.time.sleep"):
        with pytest.raises(ApiError):
            get_json_with_retry("http://example.com", max_retries=2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_http_client.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data_collection/http_client.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_http_client.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/data_collection/http_client.py tests/data_collection/test_http_client.py
git commit -m "feat: API 재시도 공통 클라이언트 추가"
```

---

## Task 3: HACCP 인증업체정보 전량 수집기

**Files:**
- Create: `src/data_collection/haccp_api.py`
- Test: `tests/data_collection/test_haccp_api.py`

**Interfaces:**
- Consumes: `get_json_with_retry` (Task 2)
- Produces: `fetch_page(page_no, api_key=None) -> dict`, `fetch_all(api_key=None) -> pandas.DataFrame`,
  `save(df, path="data/raw/haccp/certifications.parquet") -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/data_collection/test_haccp_api.py
from unittest.mock import patch
from src.data_collection import haccp_api


def _page(items, total_count):
    return {"body": {"items": [{"item": it} for it in items], "totalCount": total_count,
                      "pageNo": 1, "numOfRows": 100}}


def test_extract_items_unwraps_item_key():
    payload = _page([{"company": "A"}, {"company": "B"}], 2)
    items = haccp_api._extract_items(payload)
    assert items == [{"company": "A"}, {"company": "B"}]


def test_fetch_all_paginates_until_total_count_reached():
    page1 = _page([{"company": f"c{i}"} for i in range(100)], 150)
    page2 = _page([{"company": f"c{i}"} for i in range(100, 150)], 150)
    with patch("src.data_collection.haccp_api.fetch_page", side_effect=[page1, page2]):
        df = haccp_api.fetch_all(api_key="dummy")
    assert len(df) == 150
    assert list(df.columns) == ["company"]


def test_fetch_all_raises_on_mismatched_count():
    bad_page = _page([{"company": "A"}], 5)
    with patch("src.data_collection.haccp_api.fetch_page", return_value=bad_page):
        try:
            haccp_api.fetch_all(api_key="dummy")
            assert False, "예외가 발생해야 한다"
        except AssertionError as e:
            assert "수집건수 불일치" in str(e)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_haccp_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data_collection/haccp_api.py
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
    total_count = first["body"]["totalCount"]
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_haccp_api.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/data_collection/haccp_api.py tests/data_collection/test_haccp_api.py
git commit -m "feat: HACCP 인증업체정보 전량 수집기 추가"
```

---

## Task 4: 식품안전나라 공통 수집기 (식중독 I2848 + 회수 I0490)

**Files:**
- Create: `src/data_collection/foodsafetykorea_api.py`
- Test: `tests/data_collection/test_foodsafetykorea_api.py`

**Interfaces:**
- Consumes: `get_json_with_retry` (Task 2)
- Produces: `fetch_chunk(service_id, start, end, api_key=None) -> dict`,
  `fetch_all(service_id, api_key=None) -> pandas.DataFrame`, `save(df, path) -> None`

두 서비스(`I2848` 식중독, `I0490` 회수)가 응답 구조·페이지네이션 방식이 완전히
동일하므로(정찰로 확인) 서비스ID만 파라미터로 받는 공용 모듈 하나로 처리한다.

- [ ] **Step 1: Write the failing test**

```python
# tests/data_collection/test_foodsafetykorea_api.py
from unittest.mock import patch
import pytest
from src.data_collection import foodsafetykorea_api as fsk


def _resp(service_id, rows, total_count, code="INFO-000", msg="정상처리되었습니다."):
    return {service_id: {"total_count": str(total_count), "row": rows,
                          "RESULT": {"CODE": code, "MSG": msg}}}


def test_fetch_all_single_chunk():
    rows = [{"OCCRNC_YEAR": "2024"}]
    with patch("src.data_collection.foodsafetykorea_api.fetch_chunk",
               return_value=_resp("I2848", rows, 1)):
        df = fsk.fetch_all("I2848", api_key="dummy")
    assert len(df) == 1


def test_fetch_all_paginates_across_multiple_chunks():
    probe = _resp("I2848", [{"x": 1}], 1500)
    chunk1 = _resp("I2848", [{"x": i} for i in range(1000)], 1500)
    chunk2 = _resp("I2848", [{"x": i} for i in range(500)], 1500)
    with patch("src.data_collection.foodsafetykorea_api.fetch_chunk",
               side_effect=[probe, chunk1, chunk2]):
        df = fsk.fetch_all("I2848", api_key="dummy")
    assert len(df) == 1500


def test_fetch_all_raises_runtimeerror_on_service_error():
    err = _resp("I0490", [], 0, code="INFO-110", msg="활용신청 내역이 없습니다.")
    with patch("src.data_collection.foodsafetykorea_api.fetch_chunk", return_value=err):
        with pytest.raises(RuntimeError, match="INFO-110"):
            fsk.fetch_all("I0490", api_key="dummy")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_foodsafetykorea_api.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/data_collection/foodsafetykorea_api.py
"""식품안전나라 오픈API 공용 수집기.

I2848(식중독 발생지역별정보), I0490(회수·판매중지정보) 둘 다 동일한
응답구조 {"<서비스ID>": {"total_count", "row", "RESULT"}} 와 인덱스 기반
페이지네이션(/json/{시작}/{끝})을 쓴다 (정찰로 확인, 최대 1000건/요청).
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
    if service_id not in payload:
        raise RuntimeError(f"{service_id} 응답 구조 이상: {payload}")
    return payload[service_id]


def fetch_all(service_id: str, api_key: str = None) -> pd.DataFrame:
    first = fetch_chunk(service_id, 1, 1, api_key)
    body = _unwrap(first, service_id)
    result = body.get("RESULT", {})
    if result.get("CODE") not in _OK_CODES:
        raise RuntimeError(f"{service_id} API 오류 [{result.get('CODE')}]: {result.get('MSG')}")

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
    assert len(df) == total_count, f"{service_id} 수집건수 불일치: {len(df)} != {total_count}"
    return df


def save(df: pd.DataFrame, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/data_collection/test_foodsafetykorea_api.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/data_collection/foodsafetykorea_api.py tests/data_collection/test_foodsafetykorea_api.py
git commit -m "feat: 식품안전나라 공용 수집기 추가 (식중독 I2848, 회수 I0490)"
```

---

## Task 5: 전량 수집 오케스트레이터 스크립트

**Files:**
- Create: `scripts/collect_all.py`
- Test: `tests/scripts/test_collect_all.py`

**Interfaces:**
- Consumes: `haccp_api.fetch_all/save` (Task 3), `foodsafetykorea_api.fetch_all/save` (Task 4)
- Produces: `main() -> None` (CLI 진입점), 콘솔에 각 데이터셋 건수 출력

이 태스크에서 실제 API를 호출해 `data/raw/`를 채운다 — 여기서부터는 순수
단위테스트를 넘어 **실물 네트워크 호출이 필요한 유일한 지점**이다. 로직은
목(mock)으로 테스트하고, 마지막 스텝에서 실제로 한 번 실행해 결과를 확인한다.

- [ ] **Step 1: Write the failing test**

```python
# tests/scripts/test_collect_all.py
from unittest.mock import patch, MagicMock
import pandas as pd
from scripts import collect_all


def test_main_collects_all_three_datasets_and_saves():
    haccp_df = pd.DataFrame([{"company": "A"}])
    fp_df = pd.DataFrame([{"OCCRNC_YEAR": "2024"}])
    recall_df = pd.DataFrame([{"BSSHNM": "A"}])

    with patch("scripts.collect_all.haccp_api.fetch_all", return_value=haccp_df) as m_haccp, \
         patch("scripts.collect_all.haccp_api.save") as m_haccp_save, \
         patch("scripts.collect_all.foodsafetykorea_api.fetch_all",
               side_effect=[fp_df, recall_df]) as m_fsk, \
         patch("scripts.collect_all.foodsafetykorea_api.save") as m_fsk_save:
        collect_all.main()

    m_haccp.assert_called_once()
    m_haccp_save.assert_called_once_with(haccp_df, "data/raw/haccp/certifications.parquet")
    assert m_fsk.call_args_list[0].args[0] == "I2848"
    assert m_fsk.call_args_list[1].args[0] == "I0490"
    assert m_fsk_save.call_count == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/scripts/test_collect_all.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.collect_all'`

- [ ] **Step 3: Write minimal implementation**

```python
# scripts/collect_all.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/scripts/test_collect_all.py -v`
Expected: PASS (1 test)

- [ ] **Step 5: 실제로 한 번 실행해 데이터를 채운다 (네트워크 호출 발생)**

Run: `.venv/Scripts/python.exe scripts/collect_all.py`
Expected: 콘솔에 3개 데이터셋 건수가 출력되고 `data/raw/haccp/certifications.parquet`,
`data/raw/foodsafety/food_poisoning.parquet`, `data/raw/foodsafety/recalls.parquet`
세 파일이 생성됨. HACCP는 41,000건대, 식중독은 2,800건대, 회수는 400건 안팎이면
정찰 결과와 일치하는 것으로 정상 판단한다. 크게 다르면(자릿수가 다르면) 먼저
멈추고 원인을 확인한다.

- [ ] **Step 6: Commit**

```bash
git add scripts/collect_all.py tests/scripts/test_collect_all.py
git commit -m "feat: 전량 수집 오케스트레이터 추가, data/raw 채움"
```

---

## Task 6: 시도×연도 패널 구축

**Files:**
- Create: `src/preprocessing/build_panel.py`
- Test: `tests/preprocessing/test_build_panel.py`

**Interfaces:**
- Consumes: `normalize_sido`, `STANDARD_SIDO` (Task 1)
- Produces: `build_panel(haccp_df, fp_df) -> pandas.DataFrame` (컬럼: `sido`, `year`,
  `haccp_count`, `cases`, `patients`, `haccp_count_prev`, `haccp_growth_rate`),
  `save(panel, path="data/processed/panel_sido_year.parquet") -> None`

처치변수는 원래 설계(인증률)가 아니라 **인증업체수의 전년대비 증가율**을
쓴다 (분모 데이터 미확보 — Global Constraints 참고).

- [ ] **Step 1: Write the failing test**

```python
# tests/preprocessing/test_build_panel.py
import pandas as pd
from src.preprocessing.build_panel import (
    _haccp_active_counts, _food_poisoning_counts, build_panel, YEAR_START, YEAR_END,
)


def test_haccp_active_counts_dedups_company_within_validity_window():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-01-01", "issueenddate": "2018-01-01"},
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-06-01", "issueenddate": "2018-06-01"},
        {"area1": "서울특별시", "company": "B사", "issuedate": "2020-01-01", "issueenddate": "2023-01-01"},
    ])
    counts = _haccp_active_counts(haccp_df)
    row_2016 = counts[(counts.sido == "서울") & (counts.year == 2016)].iloc[0]
    assert row_2016["haccp_count"] == 1
    row_2021 = counts[(counts.sido == "서울") & (counts.year == 2021)].iloc[0]
    assert row_2021["haccp_count"] == 1
    row_2010 = counts[(counts.sido == "서울") & (counts.year == 2010)].iloc[0]
    assert row_2010["haccp_count"] == 0


def test_food_poisoning_counts_fills_zero_for_missing_combos():
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    counts = _food_poisoning_counts(fp_df)
    seoul_2020 = counts[(counts.sido == "서울") & (counts.year == 2020)].iloc[0]
    assert seoul_2020["cases"] == 3
    assert seoul_2020["patients"] == 30
    seoul_2021 = counts[(counts.sido == "서울") & (counts.year == 2021)].iloc[0]
    assert seoul_2021["cases"] == 0


def test_build_panel_has_no_duplicate_sido_year_keys_and_full_grid():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": "A사", "issuedate": "2015-01-01", "issueenddate": "2018-01-01"},
    ])
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    panel = build_panel(haccp_df, fp_df)
    n_sido = 16
    n_years = YEAR_END - YEAR_START + 1
    assert len(panel) == n_sido * n_years
    assert not panel.duplicated(subset=["sido", "year"]).any()


def test_build_panel_computes_growth_rate_from_previous_year():
    haccp_df = pd.DataFrame([
        {"area1": "서울특별시", "company": f"c{i}", "issuedate": "2015-01-01", "issueenddate": "2030-01-01"}
        for i in range(10)
    ] + [
        {"area1": "서울특별시", "company": f"new{i}", "issuedate": "2020-01-01", "issueenddate": "2030-01-01"}
        for i in range(2)
    ])
    fp_df = pd.DataFrame(columns=["OCCRNC_AREA", "OCCRNC_YEAR", "OCCRNC_MM", "OCCRNC_CNT", "PATNT_CNT"])
    panel = build_panel(haccp_df, fp_df)
    row_2020 = panel[(panel.sido == "서울") & (panel.year == 2020)].iloc[0]
    assert row_2020["haccp_count"] == 12
    row_2019 = panel[(panel.sido == "서울") & (panel.year == 2019)].iloc[0]
    assert row_2019["haccp_count"] == 10
    assert abs(row_2020["haccp_growth_rate"] - 0.2) < 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_build_panel.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/preprocessing/build_panel.py
"""시도×연도 패널 구축 (Stage 1-A 입력).

원래 설계(설계문서 1-A)는 처치변수로 인증률(인증업체수/전체식품업체수)을
썼으나, 분모인 전국일반음식점 데이터를 아직 확보하지 못했다(설계문서 3절).
이 버전은 **인증업체수 자체의 전년대비 증가율**을 처치변수 프록시로 쓴다.
분모 데이터 확보 후 정식 인증률로 교체하는 것은 후속 작업이다.
"""
from pathlib import Path

import pandas as pd

from src.preprocessing.region_codes import STANDARD_SIDO, normalize_sido

YEAR_START = 2010
YEAR_END = 2025  # 2026년은 연중 데이터라 연간 비교에서 제외


def _haccp_active_counts(haccp_df: pd.DataFrame) -> pd.DataFrame:
    """연도별로 유효했던(issuedate<=year<=issueenddate) 고유 업체 수를 시도별로 집계."""
    df = haccp_df.copy()
    df["sido"] = df["area1"].map(normalize_sido)
    df["issue_year"] = pd.to_datetime(df["issuedate"], errors="coerce").dt.year
    df["end_year"] = pd.to_datetime(df["issueenddate"], errors="coerce").dt.year
    df = df.dropna(subset=["sido", "issue_year", "end_year"])

    rows = []
    for year in range(YEAR_START, YEAR_END + 1):
        active = df[(df["issue_year"] <= year) & (df["end_year"] >= year)]
        counts = active.groupby("sido")["company"].nunique()
        for sido in STANDARD_SIDO:
            rows.append({"sido": sido, "year": year, "haccp_count": int(counts.get(sido, 0))})
    return pd.DataFrame(rows)


def _food_poisoning_counts(fp_df: pd.DataFrame) -> pd.DataFrame:
    """연도×시도별 식중독 발생건수·환자수 합계. 미보고 조합은 0으로 채운다."""
    df = fp_df.copy()
    grid = pd.MultiIndex.from_product(
        [STANDARD_SIDO, range(YEAR_START, YEAR_END + 1)], names=["sido", "year"]
    ).to_frame(index=False)

    if df.empty:
        merged = grid.copy()
        merged["cases"] = 0.0
        merged["patients"] = 0.0
        return merged

    df["sido"] = df["OCCRNC_AREA"].map(normalize_sido)
    df["year"] = pd.to_numeric(df["OCCRNC_YEAR"], errors="coerce")
    df["cases"] = pd.to_numeric(df["OCCRNC_CNT"], errors="coerce").fillna(0)
    df["patients"] = pd.to_numeric(df["PATNT_CNT"], errors="coerce").fillna(0)
    df = df.dropna(subset=["sido", "year"])
    df["year"] = df["year"].astype(int)

    agg = df.groupby(["sido", "year"])[["cases", "patients"]].sum().reset_index()
    merged = grid.merge(agg, on=["sido", "year"], how="left")
    merged[["cases", "patients"]] = merged[["cases", "patients"]].fillna(0)
    return merged


def build_panel(haccp_df: pd.DataFrame, fp_df: pd.DataFrame) -> pd.DataFrame:
    haccp_panel = _haccp_active_counts(haccp_df)
    fp_panel = _food_poisoning_counts(fp_df)
    panel = haccp_panel.merge(fp_panel, on=["sido", "year"], how="outer")
    panel = panel.sort_values(["sido", "year"]).reset_index(drop=True)

    panel["haccp_count_prev"] = panel.groupby("sido")["haccp_count"].shift(1)
    panel["haccp_growth_rate"] = (
        (panel["haccp_count"] - panel["haccp_count_prev"]) / panel["haccp_count_prev"]
    )
    return panel


def save(panel: pd.DataFrame, path: str = "data/processed/panel_sido_year.parquet") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_build_panel.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: 실제 raw 데이터로 패널을 만들어본다**

```python
# 인터랙티브하게 실행하거나 scripts/build_panel_run.py 로 저장해도 됨
import pandas as pd
from src.preprocessing.build_panel import build_panel, save

haccp_df = pd.read_parquet("data/raw/haccp/certifications.parquet")
fp_df = pd.read_parquet("data/raw/foodsafety/food_poisoning.parquet")
panel = build_panel(haccp_df, fp_df)
save(panel)
print(panel.describe())
print(panel[panel.year == 2024].sort_values("haccp_growth_rate", ascending=False).head())
```

Run 후 `data/processed/panel_sido_year.parquet`가 생기고, `haccp_count`가
연도가 지날수록 대체로 증가 추세인지(감소만 계속되면 로직 버그 의심) 눈으로
확인한다.

- [ ] **Step 6: Commit**

```bash
git add src/preprocessing/build_panel.py tests/preprocessing/test_build_panel.py
git commit -m "feat: 시도x연도 패널 구축 로직 추가"
```

---

## Task 7: Stage 1-A Poisson/NegBin DiD 추정

**Files:**
- Create: `src/analysis/stage1a_did.py`
- Test: `tests/analysis/test_stage1a_did.py`

**Interfaces:**
- Consumes: `build_panel` 출력 스키마(`sido`, `year`, `haccp_growth_rate`, `patients`)
- Produces: `add_treatment_flag(panel, threshold=0.05) -> pandas.DataFrame`,
  `build_design_matrix(panel) -> (X: pandas.DataFrame, y: pandas.Series)`,
  `fit_poisson(panel)`, `fit_negative_binomial(panel)` (둘 다 statsmodels
  `GLMResults` 반환), `treatment_effect_summary(result) -> dict`

- [ ] **Step 1: Write the failing test**

```python
# tests/analysis/test_stage1a_did.py
import numpy as np
import pandas as pd
from src.analysis.stage1a_did import (
    add_treatment_flag, build_design_matrix, fit_poisson, treatment_effect_summary,
)


def _toy_panel():
    rows = []
    for sido in ["서울", "부산", "대구"]:
        for year in [2020, 2021, 2022, 2023]:
            growth = 0.10 if (sido == "서울" and year >= 2022) else 0.01
            patients = 5 if (sido == "서울" and year >= 2022) else 20
            rows.append({"sido": sido, "year": year, "haccp_growth_rate": growth,
                         "patients": patients, "cases": patients // 2})
    return pd.DataFrame(rows)


def test_add_treatment_flag_marks_high_growth_rows():
    flagged = add_treatment_flag(_toy_panel(), threshold=0.05)
    seoul_2022 = flagged[(flagged.sido == "서울") & (flagged.year == 2022)].iloc[0]
    assert seoul_2022["treated"] == 1
    busan_2022 = flagged[(flagged.sido == "부산") & (flagged.year == 2022)].iloc[0]
    assert busan_2022["treated"] == 0


def test_add_treatment_flag_treats_missing_growth_as_untreated():
    panel = _toy_panel()
    panel.loc[0, "haccp_growth_rate"] = None
    flagged = add_treatment_flag(panel)
    assert flagged.loc[0, "treated"] == 0


def test_build_design_matrix_has_expected_columns():
    X, y = build_design_matrix(_toy_panel())
    assert "const" in X.columns
    assert "treated" in X.columns
    assert any(c.startswith("sido_") for c in X.columns)
    assert any(c.startswith("year_") for c in X.columns)
    assert len(y) == len(X) == 12


def test_fit_poisson_returns_treated_coefficient_and_summary():
    result = fit_poisson(_toy_panel())
    assert "treated" in result.params.index
    summary = treatment_effect_summary(result)
    assert set(summary.keys()) == {"coef", "ci_low", "ci_high", "pvalue", "irr"}
    assert np.isfinite(summary["coef"])
    assert summary["irr"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/analysis/stage1a_did.py
"""Stage 1-A: 시도x연도 패널 Poisson/NegBin DiD.

statsmodels.api 를 통째로 임포트하지 않는다 (Global Constraints 참고) —
필요한 GLM 서브모듈만 직접 임포트한다.
"""
import numpy as np
import pandas as pd
from statsmodels.genmod.families import NegativeBinomial, Poisson
from statsmodels.genmod.generalized_linear_model import GLM

TREATMENT_THRESHOLD = 0.05  # 전년대비 인증업체수 5% 이상 증가 = 처치 (EDA 후 조정 가능)


def add_treatment_flag(panel: pd.DataFrame, threshold: float = TREATMENT_THRESHOLD) -> pd.DataFrame:
    df = panel.copy()
    df["treated"] = (df["haccp_growth_rate"] >= threshold).astype(int)
    df.loc[df["haccp_growth_rate"].isna(), "treated"] = 0
    return df


def build_design_matrix(panel: pd.DataFrame):
    df = add_treatment_flag(panel)
    sido_dummies = pd.get_dummies(df["sido"], prefix="sido", drop_first=True)
    year_dummies = pd.get_dummies(df["year"], prefix="year", drop_first=True)
    X = pd.concat([df[["treated"]], sido_dummies, year_dummies], axis=1).astype(float)
    X.insert(0, "const", 1.0)
    y = df["patients"].astype(float)
    return X, y


def fit_poisson(panel: pd.DataFrame):
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=Poisson()).fit()


def fit_negative_binomial(panel: pd.DataFrame):
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=NegativeBinomial()).fit()


def treatment_effect_summary(result) -> dict:
    coef = result.params["treated"]
    ci_low, ci_high = result.conf_int().loc["treated"]
    return {
        "coef": float(coef),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pvalue": float(result.pvalues["treated"]),
        "irr": float(np.exp(coef)),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1a_did.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/analysis/stage1a_did.py tests/analysis/test_stage1a_did.py
git commit -m "feat: Stage 1-A Poisson/NegBin DiD 추정 모듈 추가"
```

---

## Task 8: 업체명 정규화 및 회수-HACCP 조인

**Files:**
- Create: `src/preprocessing/company_match.py`
- Test: `tests/preprocessing/test_company_match.py`

**Interfaces:**
- Produces: `normalize_company_name(name: str) -> str`,
  `build_haccp_lookup(haccp_df) -> dict[str, list[tuple[int, int]]]`,
  `was_certified_in_year(lookup, company_key, year) -> bool`,
  `match_recalls(recall_df, haccp_df) -> pandas.DataFrame`
  (원본 + `_key`, `recall_year`, `matched_haccp_company`, `haccp_certified_at_recall` 컬럼 추가)

- [ ] **Step 1: Write the failing test**

```python
# tests/preprocessing/test_company_match.py
import pandas as pd
from src.preprocessing.company_match import (
    normalize_company_name, build_haccp_lookup, was_certified_in_year, match_recalls,
)


def test_normalize_company_name_strips_corp_suffixes_and_spaces():
    assert normalize_company_name("주식회사 도야지식품") == "도야지식품"
    assert normalize_company_name("(주)도야지식품") == "도야지식품"
    assert normalize_company_name("도야지식품 주식회사") == "도야지식품"


def test_normalize_company_name_handles_non_string_input():
    assert normalize_company_name(None) == ""
    assert normalize_company_name(float("nan")) == ""


def test_build_haccp_lookup_indexes_by_normalized_name():
    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "issuedate": "2020-01-01", "issueenddate": "2023-01-01"},
    ])
    lookup = build_haccp_lookup(haccp_df)
    assert "도야지식품" in lookup
    assert was_certified_in_year(lookup, "도야지식품", 2021) is True
    assert was_certified_in_year(lookup, "도야지식품", 2025) is False


def test_match_recalls_flags_certified_and_uncertified_companies():
    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "issuedate": "2020-01-01", "issueenddate": "2027-01-01"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)도야지식품", "CRET_DTM": "2026-01-01 00:00:00"},
        {"BSSHNM": "전혀다른업체", "CRET_DTM": "2026-01-01 00:00:00"},
    ])
    result = match_recalls(recall_df, haccp_df)
    assert bool(result.iloc[0]["haccp_certified_at_recall"]) is True
    assert bool(result.iloc[0]["matched_haccp_company"]) is True
    assert bool(result.iloc[1]["haccp_certified_at_recall"]) is False
    assert bool(result.iloc[1]["matched_haccp_company"]) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_company_match.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/preprocessing/company_match.py
"""업체명 정규화 및 회수(I0490) <-> HACCP 인증업체 조인 (Stage 1-B 입력).

업체명에 법인격 표기(주식회사/(주)/영농조합법인 등)와 공백 차이가 있어
정확 문자열 비교로는 매칭률이 낮다. 법인격 표기를 제거한 키로 매칭한다.
정규화만으로 못 잡는 잔여 불일치(오탈자 등)는 조인율 리포트로 투명하게
남긴다(설계문서 1-B 참고) — 이 모듈이 100% 매칭을 보장하지는 않는다.
"""
import re

import pandas as pd

_CORP_SUFFIXES = [
    "농업회사법인", "영농조합법인", "주식회사", "유한회사", "협동조합",
    "합자회사", "합명회사", "(주)", "(유)", "㈜",
]


def normalize_company_name(name) -> str:
    if not isinstance(name, str):
        return ""
    key = name
    for suffix in _CORP_SUFFIXES:
        key = key.replace(suffix, "")
    return re.sub(r"\s+", "", key).strip()


def build_haccp_lookup(haccp_df: pd.DataFrame) -> dict:
    df = haccp_df.copy()
    df["_key"] = df["company"].map(normalize_company_name)
    df["issue_year"] = pd.to_datetime(df["issuedate"], errors="coerce").dt.year
    df["end_year"] = pd.to_datetime(df["issueenddate"], errors="coerce").dt.year
    lookup: dict = {}
    for _, row in df.dropna(subset=["issue_year", "end_year"]).iterrows():
        lookup.setdefault(row["_key"], []).append((int(row["issue_year"]), int(row["end_year"])))
    return lookup


def was_certified_in_year(lookup: dict, company_key: str, year: int) -> bool:
    return any(start <= year <= end for start, end in lookup.get(company_key, []))


def match_recalls(recall_df: pd.DataFrame, haccp_df: pd.DataFrame) -> pd.DataFrame:
    lookup = build_haccp_lookup(haccp_df)
    df = recall_df.copy()
    df["_key"] = df["BSSHNM"].map(normalize_company_name)
    df["recall_year"] = pd.to_datetime(df["CRET_DTM"], errors="coerce").dt.year
    df["matched_haccp_company"] = df["_key"].isin(lookup.keys())
    df["haccp_certified_at_recall"] = df.apply(
        lambda r: was_certified_in_year(lookup, r["_key"], r["recall_year"])
        if pd.notna(r["recall_year"]) else False,
        axis=1,
    )
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/preprocessing/test_company_match.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/preprocessing/company_match.py tests/preprocessing/test_company_match.py
git commit -m "feat: 업체명 정규화 및 회수-HACCP 조인 로직 추가"
```

---

## Task 9: Stage 1-B 대표성 비교 리포트

**Files:**
- Create: `src/analysis/stage1b_representation.py`
- Test: `tests/analysis/test_stage1b_representation.py`

**Interfaces:**
- Consumes: `match_recalls` 출력 스키마(`recall_year`, `matched_haccp_company`,
  `haccp_certified_at_recall`) (Task 8)
- Produces: `summarize(matched_recalls) -> dict`, `save_report(summary, path) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/analysis/test_stage1b_representation.py
import pandas as pd
from src.analysis.stage1b_representation import summarize


def test_summarize_computes_rates_within_2024_2026_window():
    df = pd.DataFrame([
        {"recall_year": 2024, "matched_haccp_company": True, "haccp_certified_at_recall": True},
        {"recall_year": 2025, "matched_haccp_company": False, "haccp_certified_at_recall": False},
        {"recall_year": 2020, "matched_haccp_company": True, "haccp_certified_at_recall": True},
    ])
    summary = summarize(df)
    assert summary["total_recalls"] == 2
    assert summary["matched_to_any_haccp_record"] == 1
    assert summary["match_rate"] == 0.5
    assert summary["certified_at_time_of_recall"] == 1
    assert summary["certified_at_recall_rate"] == 0.5


def test_summarize_handles_empty_window_without_dividing_by_zero():
    df = pd.DataFrame([
        {"recall_year": 2020, "matched_haccp_company": True, "haccp_certified_at_recall": True},
    ])
    summary = summarize(df)
    assert summary["total_recalls"] == 0
    assert summary["match_rate"] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_representation.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation**

```python
# src/analysis/stage1b_representation.py
"""Stage 1-B: 2024~2026 회수 레코드 중 HACCP 인증업체 비중 리포트.

정식 PSM 매칭 비교는 전체 미인증 업체 목록(분모)이 없어 이번 단계에서는
불가능하다(설계문서 3절). 대신 회수 발생 업체 중 HACCP 인증업체가 차지하는
비중을 절대 수치로 보고한다. 분모 데이터 확보 후 "인증업체가 전체
식품업체에서 차지하는 비중"과 비교해 과소/과대 대표 여부를 판단하는 것이
후속 작업이다.
"""
from pathlib import Path

import pandas as pd

WINDOW_START_YEAR = 2024


def summarize(matched_recalls: pd.DataFrame) -> dict:
    df = matched_recalls[matched_recalls["recall_year"] >= WINDOW_START_YEAR]
    total = len(df)
    matched = int(df["matched_haccp_company"].sum())
    certified_at_recall = int(df["haccp_certified_at_recall"].sum())
    return {
        "window_start_year": WINDOW_START_YEAR,
        "total_recalls": total,
        "matched_to_any_haccp_record": matched,
        "match_rate": matched / total if total else 0.0,
        "certified_at_time_of_recall": certified_at_recall,
        "certified_at_recall_rate": certified_at_recall / total if total else 0.0,
    }


def save_report(summary: dict, path: str = "outputs/report/stage1b_summary.csv") -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(out, index=False)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/analysis/test_stage1b_representation.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/analysis/stage1b_representation.py tests/analysis/test_stage1b_representation.py
git commit -m "feat: Stage 1-B 대표성 비교 리포트 모듈 추가"
```

---

## Task 10: 최종 실행 스크립트 + Parallel Trends 그림

**Files:**
- Create: `src/visualization/plots.py`
- Create: `scripts/run_stage1.py`
- Test: `tests/visualization/test_plots.py`, `tests/scripts/test_run_stage1.py`

**Interfaces:**
- Consumes: 모든 이전 태스크의 함수
- Produces: `plot_parallel_trends(panel, out_path) -> None` (matplotlib 그림 파일 저장),
  `main() -> None` (전체 파이프라인 실행, `outputs/figures/`와 `outputs/report/`에
  최종 산출물 저장)

- [ ] **Step 1: Write the failing test (plots)**

```python
# tests/visualization/test_plots.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/visualization/test_plots.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Write minimal implementation (plots)**

```python
# src/visualization/plots.py
"""공통 시각화 함수. matplotlib Agg 백엔드로 파일에만 저장한다(화면 표시 없음)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_parallel_trends(panel: pd.DataFrame, out_path: str) -> None:
    """처치군(treated==1 을 한 번이라도 경험한 시도) vs 대조군의 연도별
    평균 patients 추이를 그린다."""
    ever_treated = set(panel.loc[panel["treated"] == 1, "sido"])
    df = panel.copy()
    df["group"] = df["sido"].apply(lambda s: "처치군" if s in ever_treated else "대조군")
    yearly = df.groupby(["group", "year"])["patients"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    for group, sub in yearly.groupby("group"):
        ax.plot(sub["year"], sub["patients"], marker="o", label=group)
    ax.set_xlabel("연도")
    ax.set_ylabel("평균 식중독 환자수")
    ax.set_title("Parallel Trends: 처치군 vs 대조군")
    ax.legend()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/visualization/test_plots.py -v`
Expected: PASS (1 test)

- [ ] **Step 5: Write the failing test (run_stage1 orchestrator)**

```python
# tests/scripts/test_run_stage1.py
from unittest.mock import patch, MagicMock
import pandas as pd


def test_main_runs_full_pipeline_and_saves_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from scripts import run_stage1

    haccp_df = pd.DataFrame([
        {"company": "(주)도야지식품", "area1": "서울특별시",
         "issuedate": "2015-01-01", "issueenddate": "2030-01-01"},
    ])
    fp_df = pd.DataFrame([
        {"OCCRNC_AREA": "서울", "OCCRNC_YEAR": "2020", "OCCRNC_MM": "05",
         "OCCRNC_CNT": "3", "PATNT_CNT": "30"},
    ])
    recall_df = pd.DataFrame([
        {"BSSHNM": "(주)도야지식품", "CRET_DTM": "2025-01-01 00:00:00"},
    ])

    with patch("scripts.run_stage1.pd.read_parquet",
               side_effect=[haccp_df, fp_df, recall_df]):
        run_stage1.main()

    assert (tmp_path / "data" / "processed" / "panel_sido_year.parquet").exists()
    assert (tmp_path / "outputs" / "figures" / "fig3_parallel_trends.png").exists()
    assert (tmp_path / "outputs" / "report" / "stage1a_summary.csv").exists()
    assert (tmp_path / "outputs" / "report" / "stage1b_summary.csv").exists()
```

- [ ] **Step 6: Run test to verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/scripts/test_run_stage1.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.run_stage1'`

- [ ] **Step 7: Write minimal implementation (run_stage1 orchestrator)**

```python
# scripts/run_stage1.py
"""Stage 1-A/1-B 전체 파이프라인 실행.

사용법: .venv/Scripts/python.exe scripts/run_stage1.py
(사전에 scripts/collect_all.py 로 data/raw/ 가 채워져 있어야 한다)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src.preprocessing.build_panel import build_panel, save as save_panel  # noqa: E402
from src.preprocessing.company_match import match_recalls  # noqa: E402
from src.analysis.stage1a_did import (  # noqa: E402
    add_treatment_flag, fit_poisson, fit_negative_binomial, treatment_effect_summary,
)
from src.analysis.stage1b_representation import summarize, save_report  # noqa: E402
from src.visualization.plots import plot_parallel_trends  # noqa: E402

HACCP_PATH = "data/raw/haccp/certifications.parquet"
FOOD_POISONING_PATH = "data/raw/foodsafety/food_poisoning.parquet"
RECALL_PATH = "data/raw/foodsafety/recalls.parquet"


def main() -> None:
    haccp_df = pd.read_parquet(HACCP_PATH)
    fp_df = pd.read_parquet(FOOD_POISONING_PATH)
    recall_df = pd.read_parquet(RECALL_PATH)

    print("[1/4] 시도x연도 패널 구축...")
    panel = build_panel(haccp_df, fp_df)
    save_panel(panel)

    print("[2/4] Stage 1-A: Poisson/NegBin DiD 추정...")
    flagged_panel = add_treatment_flag(panel)
    poisson_result = fit_poisson(panel)
    negbin_result = fit_negative_binomial(panel)
    stage1a_summary = pd.DataFrame([
        {"model": "poisson", **treatment_effect_summary(poisson_result)},
        {"model": "negative_binomial", **treatment_effect_summary(negbin_result)},
    ])
    Path_report = Path("outputs/report")
    Path_report.mkdir(parents=True, exist_ok=True)
    stage1a_summary.to_csv(Path_report / "stage1a_summary.csv", index=False)
    print(stage1a_summary)

    plot_parallel_trends(flagged_panel, "outputs/figures/fig3_parallel_trends.png")

    print("[3/4] Stage 1-B: 업체명 조인 및 대표성 리포트...")
    matched = match_recalls(recall_df, haccp_df)
    stage1b_summary = summarize(matched)
    save_report(stage1b_summary)
    print(stage1b_summary)

    print("[4/4] 완료. outputs/figures/, outputs/report/ 확인.")


if __name__ == "__main__":
    from pathlib import Path
    main()
```

- [ ] **Step 8: Run test to verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/scripts/test_run_stage1.py -v`
Expected: PASS (1 test)

- [ ] **Step 9: 실제 raw 데이터로 전체 파이프라인을 한 번 실행한다**

Run: `.venv/Scripts/python.exe scripts/run_stage1.py`
Expected: 콘솔에 Stage 1-A 계수표(Poisson/NegBin의 `treated` 계수, IRR, p-value)와
Stage 1-B 요약(매칭률)이 출력되고, `outputs/figures/fig3_parallel_trends.png`,
`outputs/report/stage1a_summary.csv`, `outputs/report/stage1b_summary.csv`가 생성됨.

- [ ] **Step 10: Commit**

```bash
git add src/visualization/plots.py scripts/run_stage1.py tests/visualization/test_plots.py tests/scripts/test_run_stage1.py
git commit -m "feat: Stage 1 전체 파이프라인 오케스트레이터 및 시각화 추가"
```

---

## Self-Review 결과

- **스펙 커버리지**: 설계문서 1-A(시도 패널 DiD)는 Task 1,6,7,10, 1-B(업체 매칭)는
  Task 8,9,10에서 구현됨. 2절의 API 명세는 Task 3,4에 그대로 반영. 3절(미착수
  데이터)과 기획서 작성은 Global Constraints에 범위 밖으로 명시.
- **플레이스홀더 스캔**: "TODO"/"나중에" 패턴 없음. 분모 데이터 미확보로 인한
  설계 변경(인증률→증가율)은 플레이스홀더가 아니라 완결된 대체 구현임.
- **타입 일관성**: `build_panel` 출력 컬럼명(`sido`, `year`, `haccp_count`,
  `cases`, `patients`, `haccp_growth_rate`)이 Task 7·10에서 참조하는 이름과
  일치하는지, `match_recalls` 출력 컬럼명(`matched_haccp_company`,
  `haccp_certified_at_recall`, `recall_year`)이 Task 9·10과 일치하는지 확인함 — 일치.

## 이 계획 이후 (범위 밖, 후속 계획으로 별도 진행)

- 전국일반음식점/기상/인구통계 확보 후: 정식 인증률 계산, 인구 10만명당 정규화,
  기온·습도 통제변수 추가.
- Stage 1-A 강건성: Placebo test, threshold(현재 0.05) 민감도 분석.
- Stage 2·3은 실측 없이 방법론 설계로만 기획서에 기술 (사용자 확정 사항).
- 기획서(hwpx) 작성 — 그래프·수치 삽입은 수작업.
