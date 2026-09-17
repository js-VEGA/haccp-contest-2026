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
