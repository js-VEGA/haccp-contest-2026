"""Stage 1-B 심화: 회수된 업체 내부에서 인증업체와 미인증업체를 비교한다.

분모(전체 식품업체 중 인증업체 비율)가 없어도 성립하는 비교다. "인증업체가
회수를 더 당하는가"가 아니라 "회수당할 때 무엇이 다른가"를 묻기 때문이다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.preprocessing.hazard_classify import HAZARD_LABELS, classify_hazard

GRADE_ORDER = ["1등급", "2등급", "3등급"]
RARE_PRODUCT_TYPE_MIN = 10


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


def _group_rare(series: pd.Series, minimum: int = RARE_PRODUCT_TYPE_MIN) -> pd.Series:
    counts = series.value_counts()
    keep = set(counts[counts >= minimum].index)
    return series.where(series.isin(keep), "기타")


def fit_grade_ordinal(matched: pd.DataFrame, *, control_product_type: bool = True):
    """회수 등급을 순서형 종속변수로 두고 인증 여부의 효과를 추정한다.

    등급은 1등급(가장 위해)에서 3등급(경미) 방향이므로, 인증 계수가 양수이면
    "인증업체의 회수가 덜 심각한 등급에 몰린다"는 뜻이다.
    """
    df = matched[matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)].copy()
    y = pd.Series(
        pd.Categorical(df["RTRVL_GRDCD_NM"], categories=GRADE_ORDER, ordered=True),
        index=df.index,
    )
    X = pd.DataFrame(
        {"certified": df["haccp_certified_at_recall"].astype(bool).astype(float)},
        index=df.index,
    )
    if control_product_type and "PRDLST_TYPE" in df.columns:
        grouped = _group_rare(df["PRDLST_TYPE"].fillna("기타"))
        dummies = pd.get_dummies(grouped, prefix="type", drop_first=True).astype(float)
        X = pd.concat([X, dummies], axis=1)
    return OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False)


def ordinal_summary(result) -> dict:
    coef = float(result.params["certified"])
    ci_low, ci_high = result.conf_int().loc["certified"]
    return {
        "coef": coef,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pvalue": float(result.pvalues["certified"]),
        "odds_ratio": float(np.exp(coef)),
        "n": int(result.nobs),
    }


TENURE_BINS = [-0.01, 2, 5, 1000]
TENURE_LABELS = ["0-2년", "3-5년", "6년 이상"]


def _tenure_table(matched: pd.DataFrame) -> pd.DataFrame:
    df = matched[
        matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)
        & matched["years_since_cert"].notna()
    ].copy()
    if df.empty:
        return pd.DataFrame(columns=["tenure", "n", "mean_grade"])
    df["tenure"] = pd.cut(df["years_since_cert"], bins=TENURE_BINS, labels=TENURE_LABELS)
    df["grade_num"] = df["RTRVL_GRDCD_NM"].map({g: i + 1 for i, g in enumerate(GRADE_ORDER)})
    grouped = df.groupby("tenure", observed=False)["grade_num"]
    return pd.DataFrame({
        "tenure": TENURE_LABELS,
        "n": grouped.count().reindex(TENURE_LABELS).fillna(0).astype(int).to_numpy(),
        "mean_grade": grouped.mean().reindex(TENURE_LABELS).to_numpy(),
    })


def deep_dive_report(matched: pd.DataFrame) -> dict:
    grade_table = grade_by_certification(matched)
    hazard_table = hazard_by_certification(matched)
    return {
        "grade_table": grade_table,
        "hazard_table": hazard_table,
        "grade_chi2": chi_square_test(grade_table[["uncertified", "certified"]]),
        "hazard_chi2": chi_square_test(hazard_table[["uncertified", "certified"]]),
        "ordinal_raw": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=False)),
        "ordinal_controlled": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=True)),
        "tenure": _tenure_table(matched),
    }


def save_deep_dive(report: dict, out_dir: str = "outputs/report") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report["grade_table"].to_csv(out / "stage1b_grade_by_cert.csv", index=False)
    report["hazard_table"].to_csv(out / "stage1b_hazard_by_cert.csv", index=False)
    report["tenure"].to_csv(out / "stage1b_tenure.csv", index=False)
    pd.DataFrame([
        {"test": "grade_chi2", **report["grade_chi2"]},
        {"test": "hazard_chi2", **report["hazard_chi2"]},
        {"test": "ordinal_raw", **report["ordinal_raw"]},
        {"test": "ordinal_controlled", **report["ordinal_controlled"]},
    ]).to_csv(out / "stage1b_tests.csv", index=False)
