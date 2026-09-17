import math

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


def test_normalize_sido_handles_pandas_nan():
    """Regression test: pandas NaN should not crash, should return None."""
    assert normalize_sido(math.nan) is None
    assert normalize_sido(float('nan')) is None
