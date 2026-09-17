from unittest.mock import patch, MagicMock
import pandas as pd
from scripts import collect_all


def test_main_collects_all_three_datasets_and_saves():
    haccp_df = pd.DataFrame([{"company": "A"}])
    fp_df = pd.DataFrame([{"OCCRNC_YEAR": "2024"}])
    recall_df = pd.DataFrame([{"BSSHNM": "A"}])

    with patch("scripts.collect_all.haccp_api.fetch_all", return_value=haccp_df) as m_haccp, \
         patch("scripts.collect_all.haccp_api.save") as m_haccp_save, \
         patch("scripts.collect_all.foodsafetykorea_api.fetch_all",
               side_effect=[fp_df, recall_df]) as m_fsk, \
         patch("scripts.collect_all.foodsafetykorea_api.save") as m_fsk_save:
        collect_all.main()

    m_haccp.assert_called_once()
    m_haccp_save.assert_called_once_with(haccp_df, "data/raw/haccp/certifications.parquet")
    assert m_fsk.call_args_list[0].args[0] == "I2848"
    assert m_fsk.call_args_list[1].args[0] == "I0490"
    assert m_fsk_save.call_count == 2
