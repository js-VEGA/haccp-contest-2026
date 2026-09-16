"""
정찰(spike) 스크립트 — Stage 1 설계를 확정하기 전에 반드시 확인해야 할 4가지를 점검한다.

확인 항목:
  1. HACCP 인증업체정보 — 업체 식별자(사업자번호/업체명) 품질, 인증일/인증종료일 실제 채워짐 여부,
     연도 분포(연도별 신규 인증 건수 → event study에 쓸 시차가 나오는가), 취소/만료 이력 포함 여부
  2. 식중독 발생지역별 정보 — 지역 단위가 시도인지 시군구인지 (패널 분석 단위를 결정)
  3. 식품 회수·판매중지 정보 (식품안전나라 별도 포털) — 업체 식별자 유무, 주소 파싱 가능성,
     연도별 건수 (희소성 확인)

이 스크립트는 각 API에서 소량(pageNo=1, numOfRows=10~50)만 가져와 구조를 확인하는 용도다.
전량 수집 스크립트가 아니다. 원본 응답은 data/interim/recon/ 에 저장해 눈으로 검토할 수 있게 한다.

사용법:
    python scripts/recon.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import requests

# Windows 콘솔(cp949)에서 한글/특수문자 출력 시 깨지는 것 방지
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DATA_GO_KR_API_KEY, FOODSAFETYKOREA_API_KEY  # noqa: E402

INTERIM_DIR = ROOT / "data" / "interim" / "recon"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def save_raw(name: str, obj):
    path = INTERIM_DIR / f"{name}.json"
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    (원본 저장: {path.relative_to(ROOT)})")


def section(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# 1. HACCP 인증업체정보 (data.go.kr, B553748)
# ---------------------------------------------------------------------------

def check_haccp_cert():
    section("1. HACCP 인증업체정보 (CertImgListService)")
    if not DATA_GO_KR_API_KEY:
        print("  [SKIP] DATA_GO_KR_API_KEY 가 .env에 없습니다.")
        return

    url = "http://apis.data.go.kr/B553748/CertCompanyListService2/getCertCompanyListService2"
    params = {
        "ServiceKey": DATA_GO_KR_API_KEY,
        "returnType": "json",
        "pageNo": "1",
        "numOfRows": "100",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
    except Exception as e:
        print(f"  [ERROR] 요청 실패: {e}")
        return

    print(f"  status_code = {resp.status_code}")
    print(f"  실제 요청 URL: {resp.url}")
    if not resp.ok:
        print("  [ERROR] 응답 본문 (원인 확인용):")
        print("  " + resp.text[:1000])
        return
    try:
        data = resp.json()
    except Exception:
        print("  [ERROR] JSON 파싱 실패. 응답 앞부분:")
        print("  " + resp.text[:500])
        return

    save_raw("01_haccp_cert_sample", data)

    # 실제 응답 구조는 열어봐야 확실 — 흔한 패턴들을 순서대로 시도
    items = None
    for path_try in [
        lambda d: d["response"]["body"]["items"]["item"],
        lambda d: d["body"]["items"],
        lambda d: d["items"],
    ]:
        try:
            items = path_try(data)
            break
        except Exception:
            continue

    if items is None:
        print("  [WARN] 예상 JSON 구조와 다릅니다. data/interim/recon/01_haccp_cert_sample.json 을 직접 열어보세요.")
        return

    if isinstance(items, dict):
        items = [items]

    # 응답이 [{"item": {...}}, ...] 형태로 한 번 더 감싸져 있는 경우 벗겨낸다
    if items and isinstance(items[0], dict) and set(items[0].keys()) == {"item"}:
        items = [it["item"] for it in items]

    print(f"  받은 레코드 수: {len(items)}")
    if not items:
        print("  [WARN] 레코드가 0건입니다. 파라미터/키를 확인하세요.")
        return

    print(f"  필드 목록: {list(items[0].keys())}")
    print("  샘플 레코드 3건:")
    for it in items[:3]:
        print(f"    {it}")

    # 인증일 필드 후보 찾기
    date_fields = [k for k in items[0].keys() if "일" in k or "date" in k.lower() or "Dt" in k]
    print(f"  날짜 관련 필드 후보: {date_fields}")

    for field in date_fields:
        years = Counter()
        for it in items:
            v = str(it.get(field, ""))
            if len(v) >= 4 and v[:4].isdigit():
                years[v[:4]] += 1
        if years:
            print(f"  [{field}] 연도 분포 (샘플 {len(items)}건 중): {dict(sorted(years.items()))}")

    # 업체 식별자 후보
    id_fields = [k for k in items[0].keys() if "사업자" in k or "업체명" in k or "회사" in k or "명" in k]
    print(f"  업체 식별자 후보 필드: {id_fields}")

    # 종료일이 실제 채워져 있는지 (취소/만료 이력 존재 여부 판단)
    end_fields = [k for k in items[0].keys() if "종료" in k or "만료" in k]
    for field in end_fields:
        filled = sum(1 for it in items if str(it.get(field, "")).strip())
        print(f"  [{field}] 값이 채워진 레코드: {filled}/{len(items)}")


# ---------------------------------------------------------------------------
# 2. 식중독 발생지역별 정보 (data.go.kr, 1471000)
# ---------------------------------------------------------------------------

def check_food_poisoning():
    section("2. 식중독 발생지역별 정보 (FoodPoisonInfoService)")
    if not DATA_GO_KR_API_KEY:
        print("  [SKIP] DATA_GO_KR_API_KEY 가 .env에 없습니다.")
        return

    # 서비스 오퍼레이션명이 문서마다 다르게 적혀있는 경우가 있어 후보를 순서대로 시도
    candidates = [
        "getFoodPoisonInfoService",
        "getFoodPoisonStatInfo",
        "getFoodPoisonOccurrenceInfo",
    ]
    base = "http://apis.data.go.kr/1471000/FoodPoisonInfoService"

    for op in candidates:
        url = f"{base}/{op}"
        params = {
            "ServiceKey": DATA_GO_KR_API_KEY,
            "type": "json",
            "pageNo": "1",
            "numOfRows": "100",
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
        except Exception as e:
            print(f"  [{op}] 요청 실패: {e}")
            continue

        print(f"  [{op}] status_code = {resp.status_code}")
        if not resp.ok:
            print(f"  [{op}] 응답 본문: {resp.text[:300]}")
            continue
        try:
            data = resp.json()
        except Exception:
            print(f"  [{op}] JSON 아님. 응답 앞부분: {resp.text[:300]}")
            continue

        save_raw(f"02_food_poisoning_{op}", data)

        items = None
        for path_try in [
            lambda d: d["response"]["body"]["items"]["item"],
            lambda d: d["body"]["items"],
            lambda d: d["items"],
        ]:
            try:
                items = path_try(data)
                break
            except Exception:
                continue

        if items is None:
            print(f"  [{op}] 구조 불일치 — 다음 후보 시도")
            continue

        if isinstance(items, dict):
            items = [items]

        print(f"  [{op}] 성공! 레코드 수: {len(items)}")
        if items:
            print(f"  필드 목록: {list(items[0].keys())}")
            region_fields = [k for k in items[0].keys() if "지역" in k or "시도" in k or "시군구" in k]
            print(f"  지역 관련 필드: {region_fields}")
            for f in region_fields:
                sample_vals = list({str(it.get(f, "")) for it in items[:30]})
                print(f"    [{f}] 값 샘플: {sample_vals[:10]}")
            print("  샘플 레코드 3건:")
            for it in items[:3]:
                print(f"    {it}")
        return  # 성공했으면 더 이상 후보 시도 안 함

    print("  [WARN] 모든 후보 오퍼레이션이 실패했습니다. data.go.kr에서 정확한 서비스 스펙을 확인하세요.")


# ---------------------------------------------------------------------------
# 3. 식품 회수·판매중지 정보 (식품안전나라 openapi, I0490)
# ---------------------------------------------------------------------------

def check_recall():
    section("3. 식품 회수·판매중지 정보 (식품안전나라 openapi I0490)")
    if not FOODSAFETYKOREA_API_KEY:
        print("  [SKIP] FOODSAFETYKOREA_API_KEY 가 .env에 없습니다.")
        return

    # 식품안전나라 오픈API는 path 기반: /api/{key}/{서비스ID}/{타입}/{시작}/{끝}
    url = f"http://openapi.foodsafetykorea.go.kr/api/{FOODSAFETYKOREA_API_KEY}/I0490/json/1/50"
    try:
        resp = requests.get(url, timeout=15)
    except Exception as e:
        print(f"  [ERROR] 요청 실패: {e}")
        return

    print(f"  status_code = {resp.status_code}")
    print(f"  실제 요청 URL: {resp.url}")
    if not resp.ok:
        print("  [ERROR] 응답 본문:")
        print("  " + resp.text[:1000])
        return
    try:
        data = resp.json()
    except Exception:
        print("  [ERROR] JSON 파싱 실패. 응답 앞부분:")
        print("  " + resp.text[:500])
        return

    save_raw("03_recall_sample", data)

    try:
        body = data["I0490"]
        result = body.get("RESULT", {})
        print(f"  RESULT: {result}")
        items = body["row"]
    except Exception:
        print("  [WARN] 예상 JSON 구조와 다릅니다. data/interim/recon/03_recall_sample.json 을 직접 열어보세요.")
        print(f"  최상위 키: {list(data.keys())}")
        return

    print(f"  받은 레코드 수: {len(items)}")
    if not items:
        return

    print(f"  필드 목록: {list(items[0].keys())}")
    print("  샘플 레코드 3건:")
    for it in items[:3]:
        print(f"    {it}")

    biz_fields = [k for k in items[0].keys() if "업체" in k or "제조" in k or "영업" in k or "상호" in k]
    print(f"  업체 식별자 후보 필드: {biz_fields}")
    addr_fields = [k for k in items[0].keys() if "주소" in k]
    print(f"  주소 필드 후보: {addr_fields}")
    date_fields = [k for k in items[0].keys() if "일" in k or "DT" in k or "일자" in k]
    print(f"  날짜 필드 후보: {date_fields}")

    for field in date_fields:
        years = Counter()
        for it in items:
            v = str(it.get(field, ""))
            digits = "".join(ch for ch in v if ch.isdigit())
            if len(digits) >= 4:
                years[digits[:4]] += 1
        if years:
            print(f"  [{field}] 연도 분포 (샘플 {len(items)}건 중): {dict(sorted(years.items()))}")


# ---------------------------------------------------------------------------

def main():
    print("HACCP 프로젝트 정찰 스크립트")
    print(f"결과 원본은 {INTERIM_DIR.relative_to(ROOT)} 에 저장됩니다.\n")

    check_haccp_cert()
    check_food_poisoning()
    check_recall()

    section("정찰 요약 — 다음 판단에 필요한 것")
    print("""
  아래 항목들을 위 출력과 data/interim/recon/*.json 을 보고 직접 판단할 것:

  [ ] HACCP: 업체 식별자(사업자번호 등)가 실제로 유니크하게 존재하는가?
  [ ] HACCP: 인증일 연도가 여러 해에 걸쳐 분포하는가 (2018~2025 중 다양한가)?
  [ ] HACCP: 인증종료일이 채워진 레코드가 있는가 (취소/만료 이력 확인 가능 여부)?
  [ ] 식중독: 지역 필드가 시군구까지 세분화되는가, 시도까지만인가?
  [ ] 회수: 업체 식별자/주소가 HACCP 데이터와 조인 가능한 형태인가?
  [ ] 회수: 연도별 건수가 event study를 지탱할 만큼 충분한가 (너무 희소하지 않은가)?
""")


if __name__ == "__main__":
    main()
