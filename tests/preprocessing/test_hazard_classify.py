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
