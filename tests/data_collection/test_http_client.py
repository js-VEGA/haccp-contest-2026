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
    with patch("src.data_collection.http_client.requests.get", side_effect=ConnectionError("boom")) as mock_get, \
         patch("src.data_collection.http_client.time.sleep"):
        with pytest.raises(ApiError):
            get_json_with_retry("http://example.com", max_retries=2)
    assert mock_get.call_count == 2
