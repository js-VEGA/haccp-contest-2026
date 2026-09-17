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
    """무결성 검사는 -O 옵션으로 스킵될 수 있는 assert가 아니라 항상
    실행되는 명시적 예외(ValueError)여야 한다."""
    bad_page = _page([{"company": "A"}], 5)
    with patch("src.data_collection.haccp_api.fetch_page", return_value=bad_page):
        try:
            haccp_api.fetch_all(api_key="dummy")
            assert False, "예외가 발생해야 한다"
        except ValueError as e:
            assert "수집건수 불일치" in str(e)


def test_fetch_all_reports_partial_progress_and_reraises_on_mid_collection_failure(capsys):
    """411회에 달하는 장시간 수집 도중 일부 페이지가 실패하면, 그때까지
    모은 레코드 수를 최소한 로그로 남기고 원래 예외를 재발생시켜야 한다
    (전량 유실 후 원인 불명 실패가 아니라)."""
    page1 = _page([{"company": f"c{i}"} for i in range(100)], 300)

    def _side_effect(page_no, api_key=None):
        if page_no == 1:
            return page1
        raise RuntimeError("네트워크 오류")

    with patch("src.data_collection.haccp_api.fetch_page", side_effect=_side_effect):
        try:
            haccp_api.fetch_all(api_key="dummy")
            assert False, "예외가 발생해야 한다"
        except RuntimeError as e:
            assert "네트워크 오류" in str(e)
    captured = capsys.readouterr()
    assert "100건" in captured.out
    assert "페이지 2" in captured.out


def test_fetch_all_handles_totalcount_as_string():
    """Regression test: real data.go.kr API returns totalCount as string, not int."""
    page1 = {"body": {"items": [{"item": {"company": f"c{i}"}} for i in range(100)],
                      "totalCount": "150", "pageNo": 1, "numOfRows": 100}}
    page2 = {"body": {"items": [{"item": {"company": f"c{i}"}} for i in range(100, 150)],
                      "totalCount": "150", "pageNo": 2, "numOfRows": 100}}
    with patch("src.data_collection.haccp_api.fetch_page", side_effect=[page1, page2]):
        df = haccp_api.fetch_all(api_key="dummy")
    assert len(df) == 150
    assert list(df.columns) == ["company"]
