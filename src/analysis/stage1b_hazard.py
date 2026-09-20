"""Stage 1-B 심화: 회수된 업체 내부에서 인증업체와 미인증업체를 비교한다.

분모(전체 식품업체 중 인증업체 비율)가 없어도 성립하는 비교다. "인증업체가
회수를 더 당하는가"가 아니라 "회수당할 때 무엇이 다른가"를 묻기 때문이다.
"""
import pandas as pd
from scipy import stats

from src.preprocessing.hazard_classify import HAZARD_LABELS, classify_hazard

GRADE_ORDER = ["1등급", "2등급", "3등급"]


def _crosstab(series: pd.Series, certified: pd.Series, order) -> pd.DataFrame:
    table = pd.crosstab(series, certified.astype(bool))
    for column in (False, True):
        if column not in table.columns:
            table[column] = 0
    table = table.reindex(order).dropna(how="all").fillna(0)
    out = pd.DataFrame({
        "uncertified": table[False].astype(int).to_numpy(),
        "certified": table[True].astype(int).to_numpy(),
    }, index=table.index)
    total = out["uncertified"] + out["certified"]
    out["certified_rate"] = (out["certified"] / total).where(total > 0)
    return out.reset_index()


def grade_by_certification(matched: pd.DataFrame) -> pd.DataFrame:
    df = matched[matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)]
    out = _crosstab(df["RTRVL_GRDCD_NM"], df["haccp_certified_at_recall"], GRADE_ORDER)
    return out.rename(columns={out.columns[0]: "grade"})


def hazard_by_certification(matched: pd.DataFrame) -> pd.DataFrame:
    hazards = matched["RTRVLPRVNS"].map(classify_hazard).map(HAZARD_LABELS)
    order = [HAZARD_LABELS[k] for k in HAZARD_LABELS]
    out = _crosstab(hazards, matched["haccp_certified_at_recall"], order)
    return out.rename(columns={out.columns[0]: "hazard"})


def chi_square_test(table: pd.DataFrame) -> dict:
    chi2, pvalue, dof, _ = stats.chi2_contingency(table.to_numpy())
    return {
        "chi2": float(chi2),
        "dof": int(dof),
        "pvalue": float(pvalue),
        "n": int(table.to_numpy().sum()),
    }
