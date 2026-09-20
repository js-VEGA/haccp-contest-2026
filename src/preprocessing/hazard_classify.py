"""회수 사유를 HACCP 위해요소 분류 체계로 매핑한다.

HACCP은 생물학적·화학적·물리적 위해요소를 중점관리하는 제도다. 회수 사유를
이 체계로 묶으면 인증업체와 미인증업체가 어떤 유형의 위해에서 갈리는지 물을
수 있다.

검사 순서가 결과를 바꾼다. "금속"은 중금속(화학적)과 금속성이물(물리적) 양쪽에
나타나므로 물리적을 먼저 본다. "검출", "부적합" 같은 범용 단어는 어떤 유형에도
쓰지 않는다 -- 물질명이나 균종명처럼 유형을 특정하는 표현만 키워드로 쓴다.
"""
import pandas as pd

HAZARD_LABELS = {
    "biological": "생물학적",
    "chemical": "화학적",
    "physical": "물리적",
    "labeling": "표시·절차",
    "other": "기타",
}

# 검사 순서대로 나열한다. 앞선 규칙이 우선한다.
#
# 아래 목록은 브리프의 초기안(샘플 데이터 기반)에 실데이터(377건) 분류 결과를
# 반영해 보강한 것이다. 보강한 항목은 모두 균종명·물질명 등 유형을 특정하는
# 고유명사이며, "검출"·"부적합"·"기준" 같은 범용어는 추가하지 않았다.
_RULES = [
    ("physical", ["이물", "유리조각", "플라스틱조각"]),
    ("biological", [
        "세균", "대장균", "살모넬라", "리스테리아", "황색포도상",
        "클로스트리디움", "바실러스", "바실루스", "진균", "곰팡이", "효모",
        "미생물", "식중독균", "장염비브리오", "비브리오콜레라",
    ]),
    ("labeling", [
        "표시", "미표시", "영업등록", "영업신고", "무신고", "무등록",
        "허위", "과대광고", "소분판매", "수입신고",
    ]),
    ("chemical", [
        "농약", "중금속", "카드뮴", "비소", "수은", "아플라톡신",
        "벤조피렌", "MCPD", "산가", "과산화물", "타르색소", "보존료",
        "잔류용매", "이산화황", "방사능", "초산에틸", "파라핀",
        "메탄올", "니코틴", "붕산", "프탈레이트",
        "납", "니켈", "포름알데히드", "동물용의약품", "제랄레논",
        "이소시아네이트", "총용출량", "형광증백제", "디에틸렌글리콜",
        "클로르피리포스", "카벤다짐", "사카린나트륨", "아세설팜칼륨",
        "아셀렌산나트륨", "스테비올배당체", "카복시메틸셀룰로스칼슘",
        "실데나필", "타다라필", "아미노타다라필", "발기부전치료제",
        "피록시캄", "초오", "Potassium Aluminium Silicate",
    ]),
]


def classify_hazard(reason) -> str:
    if not isinstance(reason, str):
        return "other"
    for hazard, keywords in _RULES:
        if any(keyword in reason for keyword in keywords):
            return hazard
    return "other"


def classification_coverage(reasons: pd.Series) -> pd.DataFrame:
    """분류 결과의 유형별 비중. `other` 비중이 규칙 품질의 지표다."""
    hazards = reasons.map(classify_hazard)
    counts = hazards.value_counts()
    return pd.DataFrame({
        "hazard": counts.index,
        "n": counts.to_numpy(),
        "share": (counts / counts.sum()).to_numpy(),
    })
