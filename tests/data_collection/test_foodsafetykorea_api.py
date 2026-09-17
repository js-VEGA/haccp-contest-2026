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


def test_fetch_all_raises_runtimeerror_when_later_chunk_errors_after_probe_succeeds():
    """probe(1~1건 조회)는 정상(INFO-000)이었지만, 실제 페이지네이션 도중
    한 청크가 서비스 시간대 제한(ERROR-503) 등으로 실패하면, 그 청크의
    "row"가 없다고 조용히 빈 리스트로 넘어가지 말고 즉시 RuntimeError로
    드러나야 한다."""
    probe = _resp("I0490", [{"x": 1}], 1500)
    chunk1 = _resp("I0490", [{"x": i} for i in range(1000)], 1500)
    chunk2_error = _resp(
        "I0490", [], 1500, code="ERROR-503",
        msg="09시~19시에는 서비스가 제한됩니다. 이용에 참고바랍니다.",
    )
    with patch("src.data_collection.foodsafetykorea_api.fetch_chunk",
               side_effect=[probe, chunk1, chunk2_error]):
        with pytest.raises(RuntimeError, match="ERROR-503"):
            fsk.fetch_all("I0490", api_key="dummy")
