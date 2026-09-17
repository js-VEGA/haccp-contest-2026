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
    bad_page = _page([{"company": "A"}], 5)
    with patch("src.data_collection.haccp_api.fetch_page", return_value=bad_page):
        try:
            haccp_api.fetch_all(api_key="dummy")
            assert False, "예외가 발생해야 한다"
        except AssertionError as e:
            assert "수집건수 불일치" in str(e)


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
