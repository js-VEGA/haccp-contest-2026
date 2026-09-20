"""Stage 1-B 심화: 회수된 업체 내부에서 인증업체와 미인증업체를 비교한다.

분모(전체 식품업체 중 인증업체 비율)가 없어도 성립하는 비교다. "인증업체가
회수를 더 당하는가"가 아니라 "회수당할 때 무엇이 다른가"를 묻기 때문이다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.preprocessing.hazard_classify import (
    HAZARD_LABELS, classification_coverage, classify_hazard,
)

GRADE_ORDER = ["1등급", "2등급", "3등급"]
RARE_PRODUCT_TYPE_MIN = 10
GENUINE_HAZARD_LABELS = ["생물학적", "화학적", "물리적"]
BIOLOGICAL_LABEL = "생물학적"
TENURE_BINS = [-0.01, 2, 5, 1000]
TENURE_LABELS = ["0-2년", "3-5년", "6년 이상"]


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


def hazard_chi2_genuine_classes(hazard_table: pd.DataFrame) -> dict:
    """오믹니버스 카이제곱을 생물학적/화학적/물리적 3개 진짜 위해요소로만
    한정해 재계산한다.

    '표시·절차'는 표시·미등록·수입신고 등 절차 위반이지 위해요소가 아니다.
    인증업체는 정의상 등록·서류 절차를 통과했으므로 이 범주의 낮은 인증
    비율은 거의 동어반복이며, 이 범주와 '기타'(분류 실패)가 전체 카이제곱
    기여도의 97% 이상을 차지한다(표시·절차 56.5%, 생물학적 40.7%). '어떤
    위해요소 유형에서 갈리는가'를 묻는 검정에서 위해요소가 아닌 범주가
    결과를 주도하게 두지 않기 위해 이 3개 범주만으로 다시 검정한다.
    """
    subset = hazard_table[hazard_table["hazard"].isin(GENUINE_HAZARD_LABELS)]
    return chi_square_test(subset[["uncertified", "certified"]])


def hazard_chi2_biological_vs_rest(hazard_table: pd.DataFrame) -> dict:
    """생물학적 위해 vs 나머지 전체를 2x2로 압축한 검정.

    표시·절차를 둘러싼 위 함수의 우려와 무관하게 성립하는, 방향성 있는
    단독 결과다. 5개 범주 기준 본페로니 보정(alpha=0.01)을 적용해도
    살아남는다.
    """
    is_bio = hazard_table["hazard"] == BIOLOGICAL_LABEL
    bio = hazard_table.loc[is_bio, ["uncertified", "certified"]].sum()
    rest = hazard_table.loc[~is_bio, ["uncertified", "certified"]].sum()
    table = pd.DataFrame([bio, rest])
    return chi_square_test(table)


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


def _tenure_table(matched: pd.DataFrame) -> pd.DataFrame:
    """등급을 `years_since_latest_cert`(회수 시점에 유효했던 인증 중 가장
    최근 발급분 기준 경과연수) 구간별로 나눠 평균 등급을 본다.

    이름과 달리 이 변수는 "언제 처음 인증받았는가"(진짜 tenure)가 아니라
    "가장 최근 인증이 언제 발급됐는가"를 잰다. 여러 인증을 동시에 보유한
    업체(매칭 업체의 36.9%, 최대 83건)는 인증을 추가할 때마다 "최근 발급일"이
    갱신되므로, 인증 개수가 많은 업체일수록 낮은 구간(0-2년)에 쏠린다.
    실제로 구간별 평균 인증 개수는 0-2년=6.8건, 3-5년=3.2건, 6년 이상=2.4건으로,
    이 표는 사실상 업체 규모/품목 다양성 대리지표에 가깝다. 진짜 tenure를
    보려면 업체별 최초 인증연도(min issue_year)가 필요하며, 이는 별도 검증이
    필요한 후속 분석으로 남겨둔다. 이 표는 탐색적(exploratory) 참고 자료일
    뿐 결론의 근거로 쓰지 않는다.

    `mean_grade`는 1등급=1, 2등급=2, 3등급=3으로 인코딩하므로, 값이 클수록
    "회수가 덜 심각했다"는 뜻이다(등급 숫자와 위해 심각도는 반대 방향).
    """
    total_n = len(matched)
    df = matched[
        matched["RTRVL_GRDCD_NM"].isin(GRADE_ORDER)
        & matched["years_since_latest_cert"].notna()
    ].copy()
    excluded_n = total_n - len(df)
    note = (
        "years_since_latest_cert=최근 유효 인증 발급 후 경과연수(진짜 tenure 아님, "
        "다인증업체는 저구간에 쏠림, 탐색적 분석); "
        "mean_grade: 1=1등급(위해 최대)~3=3등급(경미), 값이 클수록 덜 심각; "
        f"excluded_n={excluded_n}건은 등급 미상 또는 인증 이력 없음(미인증 포함)으로 제외."
    )
    if df.empty:
        return pd.DataFrame(columns=["tenure", "n", "mean_grade", "excluded_n", "note"])
    df["tenure"] = pd.cut(df["years_since_latest_cert"], bins=TENURE_BINS, labels=TENURE_LABELS)
    df["grade_num"] = df["RTRVL_GRDCD_NM"].map({g: i + 1 for i, g in enumerate(GRADE_ORDER)})
    grouped = df.groupby("tenure", observed=False)["grade_num"]
    return pd.DataFrame({
        "tenure": TENURE_LABELS,
        "n": grouped.count().reindex(TENURE_LABELS).fillna(0).astype(int).to_numpy(),
        "mean_grade": grouped.mean().reindex(TENURE_LABELS).to_numpy(),
        "excluded_n": excluded_n,
        "note": note,
    })


def deep_dive_report(matched: pd.DataFrame) -> dict:
    if "haccp_certified_at_recall" not in matched.columns:
        raise ValueError(
            "매칭된 회수 데이터에 'haccp_certified_at_recall' 열이 없습니다. "
            "이 열은 src.preprocessing.company_match.match_recalls()의 출력물에서만 "
            "생성됩니다 -- deep_dive_report()에는 match_recalls()가 반환한 DataFrame을 "
            "(선택적으로 recall_year로 필터링해서) 전달하세요."
        )
    grade_table = grade_by_certification(matched)
    hazard_table = hazard_by_certification(matched)
    coverage = classification_coverage(matched["RTRVLPRVNS"])
    return {
        "grade_table": grade_table,
        "hazard_table": hazard_table,
        "hazard_coverage": coverage,
        "grade_chi2": chi_square_test(grade_table[["uncertified", "certified"]]),
        "hazard_chi2": chi_square_test(hazard_table[["uncertified", "certified"]]),
        "hazard_chi2_genuine_classes": hazard_chi2_genuine_classes(hazard_table),
        "hazard_chi2_biological_vs_rest": hazard_chi2_biological_vs_rest(hazard_table),
        "ordinal_raw": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=False)),
        "ordinal_controlled": ordinal_summary(
            fit_grade_ordinal(matched, control_product_type=True)),
        "tenure": _tenure_table(matched),
    }


_TEST_NOTES = {
    "grade_chi2": "등급(1~3등급) x 인증여부 3x2 카이제곱 (전수, 오믹니버스).",
    "hazard_chi2": "위해요소 5범주(생물학적/화학적/물리적/표시·절차/기타) x 인증여부 "
                   "오믹니버스 카이제곱 -- 표시·절차·기타가 기여도 대부분을 차지하므로 "
                   "단독 해석 시 아래 두 분해 행을 함께 봐야 한다.",
    "hazard_chi2_genuine_classes": "위 오믹니버스를 생물학적/화학적/물리적 3범주로 "
                                    "한정한 분해. 표시·절차(절차 위반, 위해요소 아님)와 "
                                    "기타(분류 실패)를 제외했다.",
    "hazard_chi2_biological_vs_rest": "생물학적 위해 vs 나머지 4범주 합산, 2x2 카이제곱. "
                                       "5범주 기준 본페로니 보정(alpha/5=0.01)에서도 유의.",
    "ordinal_raw": "회수등급(1~3, 순서형) 대비 인증여부 로짓 계수. coef/ci_low/ci_high는 "
                    "로그오즈, odds_ratio=exp(coef). 품목유형 통제 없음. coef>0 = 인증업체일수록 "
                    "회수가 덜 심각한 방향.",
    "ordinal_controlled": "ordinal_raw와 동일 모형에 품목유형(6수준, 희귀 품목은 '기타'로 "
                           "병합) 더미를 통제변수로 추가. coef/ci_low/ci_high는 로그오즈, "
                           "odds_ratio=exp(coef).",
}


def save_deep_dive(report: dict, out_dir: str = "outputs/report") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report["grade_table"].to_csv(out / "stage1b_grade_by_cert.csv", index=False)
    report["hazard_table"].to_csv(out / "stage1b_hazard_by_cert.csv", index=False)
    report["tenure"].to_csv(out / "stage1b_tenure.csv", index=False)
    if "hazard_coverage" in report:
        report["hazard_coverage"].to_csv(out / "stage1b_hazard_coverage.csv", index=False)
    tests = pd.DataFrame([
        {"test": "grade_chi2", **report["grade_chi2"]},
        {"test": "hazard_chi2", **report["hazard_chi2"]},
        {"test": "hazard_chi2_genuine_classes", **report["hazard_chi2_genuine_classes"]},
        {"test": "hazard_chi2_biological_vs_rest", **report["hazard_chi2_biological_vs_rest"]},
        {"test": "ordinal_raw", **report["ordinal_raw"]},
        {"test": "ordinal_controlled", **report["ordinal_controlled"]},
    ])
    tests["dof"] = tests["dof"].astype("Int64")
    tests["note"] = tests["test"].map(_TEST_NOTES)
    tests.to_csv(out / "stage1b_tests.csv", index=False)
