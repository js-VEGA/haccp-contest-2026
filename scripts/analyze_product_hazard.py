"""품목유형 x 위해요소 교차분석 (Stage 1-C).

Stage 1-B는 '인증 여부'를 설명축으로 썼으나, 그 축에서 나온 유의성은
표시·절차 위반(무등록·무신고 영업)이 비교군에 섞여 생긴 인공물이었다.
HACCP 인증업체는 정의상 등록 영업자이므로 그 범주에 속할 수 없고,
1등급 회수의 77.9%가 그 범주다.

이 스크립트는 표시·절차와 분류실패(기타)를 제외한 '진짜 위해요소'
3범주만으로, 설명축을 품목유형으로 바꿔 재검정한다. 결과는 인증 여부
축과 달리 강한 연관을 보이며, 인증업체 부분표본에서도 유지된다.

실행: .venv/Scripts/python.exe scripts/analyze_product_hazard.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.company_match import build_haccp_lookup, normalize_company_name
from src.preprocessing.hazard_classify import classify_hazard

WINDOW_START_YEAR = 2024
GENUINE_HAZARDS = ["biological", "chemical", "physical"]
# 4개 주요 품목유형 외는 셀이 작아 '기타'로 병합한다.
MAJOR_PRODUCT_TYPES = ["가공식품", "건강기능식품", "농산물", "축산물"]
HAZARD_KO = {"biological": "생물학적", "chemical": "화학적", "physical": "물리적"}


def load_recalls() -> pd.DataFrame:
    """회수 데이터에 인증여부·위해요소·품목유형을 붙여 반환한다."""
    recalls = pd.read_parquet("data/raw/foodsafety/recalls.parquet")
    haccp = pd.read_parquet("data/raw/haccp")

    # CRET_DTM은 '2500-12-31' 류 센티널을 포함할 수 있으므로 문자열 슬라이스로
    # 연도를 뽑는다 (pd.to_datetime은 pandas Timestamp 상한을 넘겨 행을 지운다).
    recalls["year"] = pd.to_numeric(
        recalls["CRET_DTM"].astype(str).str.slice(0, 4), errors="coerce"
    )
    recalls = recalls[recalls["year"] >= WINDOW_START_YEAR].copy()

    lookup = build_haccp_lookup(haccp)
    keys = recalls["BSSHNM"].map(normalize_company_name)
    recalls["certified"] = [
        any(start <= year <= end for start, end in lookup.get(key, []))
        for key, year in zip(keys, recalls["year"])
    ]
    recalls["hazard"] = recalls["RTRVLPRVNS"].map(classify_hazard)
    recalls["product_type"] = recalls["PRDLST_TYPE"].where(
        recalls["PRDLST_TYPE"].isin(MAJOR_PRODUCT_TYPES), "기타"
    )
    return recalls


def cramers_v(chi2: float, n: int, table_shape: tuple[int, int]) -> float:
    return float(np.sqrt(chi2 / (n * (min(table_shape) - 1))))


def crosstab_with_test(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict]:
    table = pd.crosstab(df["product_type"], df["hazard"])
    chi2, pvalue, dof, _ = stats.chi2_contingency(table)
    stat = {
        "subset": label,
        "n": int(len(df)),
        "chi2": float(chi2),
        "dof": int(dof),
        "pvalue": float(pvalue),
        "cramers_v": cramers_v(chi2, len(df), table.shape),
    }
    return table, stat


def contaminated_axis_tests(recalls: pd.DataFrame) -> pd.DataFrame:
    """'인증 여부' 축의 유의성이 표시·절차 때문이었음을 보이는 대조 검정."""
    graded = recalls[recalls["RTRVL_GRDCD_NM"].isin(["1등급", "2등급", "3등급"])]
    rows = []

    for label, subset in [
        ("등급x인증 (전수)", graded),
        ("등급x인증 (표시·절차 제외)", graded[graded["hazard"] != "labeling"]),
    ]:
        table = pd.crosstab(subset["RTRVL_GRDCD_NM"], subset["certified"])
        chi2, pvalue, dof, _ = stats.chi2_contingency(table)
        rows.append({"test": label, "chi2": chi2, "dof": dof,
                     "pvalue": pvalue, "n": int(len(subset))})

    for label, subset in [
        ("생물학적vs나머지 (표시·절차 포함)", recalls),
        ("생물학적vs나머지 (진짜 위해요소만)",
         recalls[recalls["hazard"].isin(GENUINE_HAZARDS)]),
    ]:
        is_bio = subset["hazard"] == "biological"
        table = pd.crosstab(is_bio, subset["certified"])
        chi2, pvalue, dof, _ = stats.chi2_contingency(table)
        rows.append({"test": label, "chi2": chi2, "dof": dof,
                     "pvalue": pvalue, "n": int(len(subset))})

    # 위해요소 유형 '내부'에서는 인증 여부가 심각도를 설명하지 못한다.
    for hazard in ["biological", "chemical"]:
        subset = graded[graded["hazard"] == hazard]
        table = pd.crosstab(subset["certified"], subset["RTRVL_GRDCD_NM"])
        chi2, pvalue, dof, _ = stats.chi2_contingency(table)
        rows.append({"test": f"{HAZARD_KO[hazard]} 내부 등급x인증",
                     "chi2": chi2, "dof": dof, "pvalue": pvalue,
                     "n": int(len(subset))})

    grade1 = graded[graded["RTRVL_GRDCD_NM"] == "1등급"]
    rows.append({
        "test": "참고: 1등급 중 표시·절차 비중",
        "chi2": np.nan, "dof": np.nan,
        "pvalue": np.nan, "n": int(len(grade1)),
        "note": f"{(grade1['hazard'] == 'labeling').sum()}/{len(grade1)}건 "
                f"= {(grade1['hazard'] == 'labeling').mean() * 100:.1f}%",
    })
    return pd.DataFrame(rows)


def main() -> None:
    recalls = load_recalls()
    genuine = recalls[recalls["hazard"].isin(GENUINE_HAZARDS)].copy()

    out_dir = Path("outputs/report")
    out_dir.mkdir(parents=True, exist_ok=True)

    tables, stats_rows = {}, []
    for label, subset in [("전체", genuine), ("인증업체", genuine[genuine["certified"]])]:
        table, stat = crosstab_with_test(subset, label)
        tables[label], _ = table, stats_rows.append(stat)

        share = (table.div(table.sum(axis=1), axis=0) * 100).round(1)
        share.columns = [f"{HAZARD_KO[c]}_비율" for c in share.columns]
        table.columns = [HAZARD_KO[c] for c in table.columns]
        combined = pd.concat([table, share], axis=1)
        combined.to_csv(out_dir / f"stage1c_product_hazard_{label}.csv",
                        encoding="utf-8-sig")
        print(f"\n=== 품목유형 x 위해요소 [{label}] (n={stat['n']}) ===")
        print(combined.to_string())
        print("chi2=%.2f df=%d p=%.3g Cramer's V=%.3f"
              % (stat["chi2"], stat["dof"], stat["pvalue"], stat["cramers_v"]))

    pd.DataFrame(stats_rows).to_csv(
        out_dir / "stage1c_tests.csv", index=False, encoding="utf-8-sig")

    contaminated = contaminated_axis_tests(recalls)
    contaminated.to_csv(out_dir / "stage1c_certification_axis_null.csv",
                        index=False, encoding="utf-8-sig")
    print("\n=== '인증 여부' 축 대조 검정 ===")
    print(contaminated.to_string(index=False))
    print(f"\n저장 완료: {out_dir}/stage1c_*.csv")


if __name__ == "__main__":
    main()
