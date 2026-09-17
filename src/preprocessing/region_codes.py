"""시도명 표기를 16개 표준 코드로 정규화한다.

각 데이터 소스가 서로 다른 시도 표기를 쓴다:
- HACCP(area1): "충청북도" 같은 정식 명칭
- 식중독(OCCRNC_AREA): "충북" 같은 약칭. 전남·광주는 "전남광주"로만 합쳐서
  제공되고 개별 "전남"/"광주" 행은 없음(정찰로 확인).
- 회수(ADDR): "충청남도 청양군" 처럼 정식 명칭 뒤에 시군구가 붙은 주소 문자열.

세 소스를 조인 가능하게 하려고 전남·광주를 합친 16개 단위로 통일한다.
"""

import math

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

    매칭 실패 시(예: "불명", 빈 문자열, None, pandas NaN) None을 반환한다.
    """
    if not raw:
        return None
    # pandas NaN and other float NaN values: bool(float('nan')) is True, so check explicitly
    if isinstance(raw, float) and math.isnan(raw):
        return None
    raw = raw.strip()
    if raw in _NAME_MAP:
        return _NAME_MAP[raw]
    first_token = raw.split()[0] if raw.split() else ""
    return _NAME_MAP.get(first_token)
