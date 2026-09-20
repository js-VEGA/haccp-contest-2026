import pandas as pd
from src.preprocessing.hazard_classify import (
    HAZARD_LABELS, classification_coverage, classify_hazard,
)


def test_classifies_physical_hazard():
    assert classify_hazard("금속성이물 기준 규격 부적합") == "physical"


def test_classifies_biological_hazard():
    assert classify_hazard("세균수 기준 규격 부적합") == "biological"
    assert classify_hazard("대장균 기준 규격 부적합") == "biological"


def test_classifies_chemical_hazard():
    assert classify_hazard("잔류농약 기준 초과") == "chemical"
    assert classify_hazard("3-MCPD 기준 규격 초과") == "chemical"


def test_classifies_labeling_violation():
    assert classify_hazard("영업등록을 하지 않고 식품을 제조") == "labeling"
    assert classify_hazard("제조일자 미표시") == "labeling"


def test_unknown_reason_falls_back_to_other():
    assert classify_hazard("도저히 분류할 수 없는 사유") == "other"


def test_null_reason_is_other():
    assert classify_hazard(None) == "other"
    assert classify_hazard(float("nan")) == "other"


def test_physical_checked_before_chemical():
    # "금속"은 중금속(화학적)과 금속성이물(물리적) 양쪽에 나타난다.
    # 이물이 명시되면 물리적이어야 한다.
    assert classify_hazard("금속성이물 검출") == "physical"


def test_every_label_has_korean_name():
    for key in ["biological", "chemical", "physical", "labeling", "other"]:
        assert key in HAZARD_LABELS
        assert HAZARD_LABELS[key]


def test_coverage_reports_share_per_hazard():
    reasons = pd.Series([
        "세균수 기준 규격 부적합",
        "금속성이물 기준 규격 부적합",
        "분류 불가 사유",
        "분류 불가 사유2",
    ])
    cov = classification_coverage(reasons)
    assert list(cov.columns) == ["hazard", "n", "share"]
    assert cov["n"].sum() == 4
    assert cov["share"].sum() == 1.0


# 아래는 Step 5(실데이터 감사)에서 브리프의 초기 키워드 목록에 추가한 항목에
# 대한 회귀 테스트다. 각 사례 문자열은 `data/raw/foodsafety/recalls.parquet`의
# `RTRVLPRVNS`에서 그대로 가져온 실제 회수 사유이며(합성 문자열이 아님), 파일
# 자체는 테스트 시점에 읽지 않는다 -- 데이터 파일 없이도 테스트가 통과해야
# 하므로 문자열을 리터럴로 박아 넣었다. 위해 유형(계열)별로 묶어 실패 시 어느
# 계열이 깨졌는지 바로 알 수 있게 했다.

def test_chemical_heavy_metal_keywords():
    assert classify_hazard("납 기준 규격 부적합") == "chemical"
    assert classify_hazard("니켈 기준 규격 부적합") == "chemical"
    assert classify_hazard("니켈 용출 기준 위반") == "chemical"


def test_chemical_mycotoxin_keyword():
    assert classify_hazard("제랄레논 기준 규격 부적합") == "chemical"
    assert classify_hazard("제랄레논 기준치 초과") == "chemical"


def test_chemical_pesticide_and_fungicide_keywords():
    assert classify_hazard("클로르피리포스 기준 규격 부적합") == "chemical"
    assert classify_hazard("중국산 건조 목이버섯에서 카벤다짐 기준초과") == "chemical"


def test_chemical_packaging_migration_keywords():
    # 기구/용기포장에서 식품으로 이행하는 화학물질 관련 사유.
    assert classify_hazard("포름알데히드 초과") == "chemical"
    assert classify_hazard("이소시아네이트 기준 규격 부적합") == "chemical"
    assert classify_hazard("총용출량 기준 규격 부적합") == "chemical"
    assert classify_hazard("형광증백제 검출") == "chemical"
    assert classify_hazard("디에틸렌글리콜(μg/g) 부적합") == "chemical"


def test_chemical_veterinary_drug_keyword():
    assert classify_hazard("동물용의약품 기준 초과") == "chemical"


def test_chemical_food_additive_keywords():
    assert classify_hazard("식품첨가물(사카린나트륨) 검출") == "chemical"
    assert classify_hazard("인공감미료(아세설팜칼륨) 검출") == "chemical"
    assert classify_hazard("식품첨가물(아셀렌산나트륨) 기준 규격 부적합") == "chemical"
    assert classify_hazard("스테비올배당체 및 효소처리스테비아 기준 부적합") == "chemical"
    assert classify_hazard("식품첨가물(카복시메틸셀룰로스칼슘) 사용 기준 위반") == "chemical"
    assert classify_hazard(
        "한시적 기준 및 규격이 정하지 아니한 식품첨가물 사용(Potassium Aluminium Silicate)"
    ) == "chemical"


def test_chemical_pharmaceutical_adulterant_keywords():
    assert classify_hazard("실데나필, 타다라필, 아미노타다라필 검출") == "chemical"
    assert classify_hazard("발기부전치료제 및 유사물질 검출") == "chemical"
    assert classify_hazard("피록시캄 등 검출") == "chemical"


def test_chemical_natural_toxin_keyword():
    assert classify_hazard("식품원료로 사용할수 없는 초오를 포함한 제품 판매") == "chemical"


def test_biological_added_species_keywords():
    # "바실루스"는 기존 "바실러스"와 다른 표기(모음)를 쓰는 실제 사유,
    # "비브리오콜레라"는 기존 "장염비브리오"와 다른 균종이다.
    assert classify_hazard("바실루스세레우스 기준 규격 부적합") == "biological"
    assert classify_hazard("비브리오콜레라균 검출") == "biological"


def test_labeling_import_declaration_keyword():
    assert classify_hazard(
        "식약처에 수입신고하지 아니한 식품용 기구 및 용기포장 수입·판매"
    ) == "labeling"
