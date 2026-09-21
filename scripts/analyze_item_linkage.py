"""회수-인증 연계 품질 검증 (Stage 1-D).

Stage 1-B/1-C는 회수 업체명을 HACCP 인증업체명과 맞춰 '인증업체 회수'를
판정했다. 두 데이터에는 공통 식별자가 없다 -- HACCP 인증 데이터는
인증번호(appointno)만, 회수 데이터는 인허가번호(LCNS_NO)와
품목제조보고번호(PRDLST_REPORT_NO)만 갖는다. 그래서 업체명 매칭이 유일한
연결 수단이었다.

이 스크립트는 그 연결이 실제로 무엇을 뜻하는지 두 방향으로 검증한다.
  1) 지역 일치: 회수 주소의 시도가 동명 인증업체의 시도 중 하나인가
  2) 품목 일치: 회수된 품목이 그 업체가 HACCP 인증받은 품목인가

업체 단위 '인증업체'와 품목 단위 'HACCP 관리 대상 제품'은 다르다.
인증은 품목(유형)별로 부여되므로, 인증업체가 인증받지 않은 품목으로
회수되면 그건 HACCP 관리 실패의 증거가 아니다.

실행: .venv/Scripts/python.exe scripts/analyze_item_linkage.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.company_match import build_haccp_lookup, normalize_company_name
from src.preprocessing.hazard_classify import classify_hazard
from src.preprocessing.region_codes import normalize_sido

WINDOW_START_YEAR = 2024
HAZARD_KO = {"biological": "생물학적", "chemical": "화학적", "physical": "물리적",
             "labeling": "표시·절차", "other": "기타"}
# 위해요소 → 우선 확인할 HACCP 관리 지점. 회수 1건이 들어왔을 때
# 사후관리 점검을 어디서부터 볼지 정하는 규칙이다.
HAZARD_TO_CCP = {
    "biological": "가열·살균 온도/시간, 냉각·보관 온도, 세척·소독 기록",
    "chemical": "원료 입고검사 성적서, 첨가물 계량·사용기준, 용매 잔류 관리",
    "physical": "금속검출기·X-ray 검교정 및 통과시험 기록, 이물 선별 공정",
    "labeling": "표시사항 검수, 영업 신고·등록 사항",
    "other": "사유 원문 확인 후 지정",
}

_ITEM_NOISE = re.compile(r"[\s\.ㆍ·‧・]")


def normalize_item(name) -> str:
    """'과.채주스'와 '과ㆍ채주스'처럼 구분점 표기만 다른 품목명을 같게 만든다."""
    return _ITEM_NOISE.sub("", str(name))


def item_tokens(values: pd.Series) -> set[str]:
    """인증 품목명은 '소시지,베이컨류,양념육'처럼 한 칸에 여러 개가 들어 있다."""
    tokens = set()
    for value in values.dropna().astype(str):
        for part in re.split(r"[,/]", value):
            part = normalize_item(part)
            if part:
                tokens.add(part)
    return tokens


def item_matches(recalled: str, certified: set[str], lenient: bool) -> bool:
    target = normalize_item(recalled)
    if target in certified:
        return True
    if lenient:
        # '즉석조리식품' vs '레토르트식품(즉석조리식품)' 같은 포함 관계
        return any(target in c or c in target for c in certified if len(c) >= 2)
    return False


def _sido_of(address) -> str | None:
    head = str(address).split()[0] if str(address).strip() else ""
    try:
        return normalize_sido(head)
    except Exception:
        return None


def build_linkage(recalls: pd.DataFrame, haccp: pd.DataFrame) -> pd.DataFrame:
    recalls = recalls.copy()
    haccp = haccp.copy()
    recalls["year"] = pd.to_numeric(
        recalls["CRET_DTM"].astype(str).str.slice(0, 4), errors="coerce")
    recalls = recalls[recalls["year"] >= WINDOW_START_YEAR].copy()

    lookup = build_haccp_lookup(haccp)
    haccp["key"] = haccp["company"].map(normalize_company_name)
    recalls["key"] = recalls["BSSHNM"].map(normalize_company_name)
    recalls["certified_firm"] = [
        any(start <= year <= end for start, end in lookup.get(key, []))
        for key, year in zip(recalls["key"], recalls["year"])
    ]
    recalls["hazard"] = recalls["RTRVLPRVNS"].map(classify_hazard)

    firm_sidos = (haccp.assign(sido=haccp["area1"].map(_sido_of))
                  .groupby("key")["sido"].agg(lambda s: set(s.dropna())))
    firm_items = haccp.groupby("key")["businessitemNm"].agg(item_tokens)

    recalls["recall_sido"] = recalls["ADDR"].map(_sido_of)
    sidos = recalls["key"].map(firm_sidos)
    items = recalls["key"].map(firm_items)
    recalls["same_name_multi_sido"] = [
        isinstance(s, set) and len(s) > 1 for s in sidos]
    recalls["region_consistent"] = [
        isinstance(s, set) and rs in s for rs, s in zip(recalls["recall_sido"], sidos)]
    recalls["item_certified_strict"] = [
        isinstance(i, set) and item_matches(p, i, lenient=False)
        for p, i in zip(recalls["PRDLST_CD_NM"], items)]
    recalls["item_certified"] = [
        isinstance(i, set) and item_matches(p, i, lenient=True)
        for p, i in zip(recalls["PRDLST_CD_NM"], items)]
    recalls["haccp_scope_recall"] = (recalls["certified_firm"]
                                     & recalls["item_certified"]
                                     & recalls["region_consistent"])
    return recalls


def matched_appointments(linked: pd.DataFrame, haccp: pd.DataFrame) -> pd.Series:
    """인증 품목 회수 1건마다, 회수 시점에 유효했던 해당 품목의 인증번호를 찾는다.

    운영 환경에서 공통 식별자가 있다면 이 결과가 조인 한 번으로 나온다.
    지금은 업체명+품목명 매칭으로 재구성한 것이다.
    """
    haccp = haccp.copy()
    haccp["key"] = haccp["company"].map(normalize_company_name)
    haccp["start"] = pd.to_numeric(haccp["issuedate"].astype(str).str.slice(0, 4), errors="coerce")
    haccp["end"] = pd.to_numeric(haccp["issueenddate"].astype(str).str.slice(0, 4), errors="coerce")
    haccp["tokens"] = haccp["businessitemNm"].map(lambda v: item_tokens(pd.Series([v])))
    by_key = {k: g for k, g in haccp.groupby("key")}

    found = []
    for _, row in linked.iterrows():
        group = by_key.get(row["key"])
        if group is None:
            found.append("")
            continue
        hits = [
            a for a, toks, st, en in zip(group["appointno"], group["tokens"],
                                          group["start"], group["end"])
            if st <= row["year"] <= en and item_matches(row["PRDLST_CD_NM"], toks, lenient=True)
        ]
        found.append(";".join(sorted(set(hits))))
    return pd.Series(found, index=linked.index)


def main() -> None:
    recalls = pd.read_parquet("data/raw/foodsafety/recalls.parquet")
    haccp = pd.read_parquet("data/raw/haccp")
    linked = build_linkage(recalls, haccp)
    firm = linked[linked["certified_firm"]]

    out_dir = Path("outputs/report")
    out_dir.mkdir(parents=True, exist_ok=True)

    funnel = pd.DataFrame([
        ("분석 대상 회수 (2024~)", len(linked)),
        ("업체명 기준 '인증업체' 회수", len(firm)),
        ("  └ 동명 인증업체가 여러 시도에 존재", int(firm["same_name_multi_sido"].sum())),
        ("  └ 회수 주소 시도와 인증업체 시도 일치", int(firm["region_consistent"].sum())),
        ("  └ 회수 품목이 인증 품목과 정확히 일치(표기 정규화)", int(firm["item_certified_strict"].sum())),
        ("  └ 회수 품목이 인증 품목과 일치(포함관계 허용)", int(firm["item_certified"].sum())),
        ("HACCP 인증 품목 회수 (지역+품목 모두 일치)", int(firm["haccp_scope_recall"].sum())),
    ], columns=["단계", "건수"])
    funnel["인증업체 회수 대비"] = (funnel["건수"] / len(firm) * 100).round(1)
    funnel.loc[:0, "인증업체 회수 대비"] = None
    funnel.to_csv(out_dir / "stage1d_linkage_funnel.csv", index=False, encoding="utf-8-sig")
    print("=== 연계 검증 퍼널 ===")
    print(funnel.to_string(index=False))

    by_type = (firm.groupby("PRDLST_TYPE")
               .agg(인증업체회수=("key", "size"),
                    인증품목회수=("haccp_scope_recall", "sum"))
               .sort_values("인증업체회수", ascending=False))
    by_type["인증품목비율"] = (by_type["인증품목회수"] / by_type["인증업체회수"] * 100).round(1)
    by_type.to_csv(out_dir / "stage1d_scope_by_product_type.csv", encoding="utf-8-sig")
    print("\n=== 품목유형별: 인증업체 회수 중 인증 품목 회수 ===")
    print(by_type.to_string())

    scope = firm[firm["haccp_scope_recall"]]
    hz = (scope.groupby(["PRDLST_TYPE", "hazard"]).size().unstack(fill_value=0)
          .rename(columns=HAZARD_KO))
    hz["합계"] = hz.sum(axis=1)
    hz.to_csv(out_dir / "stage1d_scope_hazard.csv", encoding="utf-8-sig")
    print("\n=== HACCP 인증 품목 회수의 위해요소 ===")
    print(hz.to_string())
    total = scope["hazard"].value_counts()
    print("\n전체:", {HAZARD_KO[k]: int(v) for k, v in total.items()})

    ccp = pd.DataFrame(
        [(HAZARD_KO[k], int(total.get(k, 0)), v) for k, v in HAZARD_TO_CCP.items()],
        columns=["위해요소", "인증품목회수", "우선 점검 관리지점"])
    ccp.to_csv(out_dir / "stage1d_hazard_to_ccp.csv", index=False, encoding="utf-8-sig")

    triggers = scope.copy()
    triggers["인증번호"] = matched_appointments(triggers, haccp)
    triggers["위해요소"] = triggers["hazard"].map(HAZARD_KO)
    triggers["우선 점검 관리지점"] = triggers["hazard"].map(HAZARD_TO_CCP)
    triggers = triggers.rename(columns={
        "CRET_DTM": "회수등록일시", "BSSHNM": "업체명", "PRDLST_CD_NM": "품목",
        "PRDTNM": "제품명", "RTRVLPRVNS": "회수사유", "RTRVL_GRDCD_NM": "회수등급"})
    cols = ["회수등록일시", "업체명", "품목", "제품명", "회수사유", "회수등급",
            "위해요소", "인증번호", "우선 점검 관리지점"]
    triggers = triggers[cols].sort_values("회수등록일시", ascending=False)
    triggers.to_csv(out_dir / "stage1d_trigger_list.csv", index=False, encoding="utf-8-sig")
    print(f"\n=== 사후관리 트리거 목록 (시연): {len(triggers)}건, "
          f"인증번호 특정 {int((triggers['인증번호'] != '').sum())}건 ===")
    print(triggers.head(5)[["회수등록일시", "품목", "위해요소", "인증번호"]].to_string(index=False))

    yearly = (linked.groupby("year")
              .agg(전체회수=("key", "size"),
                   인증업체회수=("certified_firm", "sum"),
                   인증품목회수=("haccp_scope_recall", "sum")))
    yearly.to_csv(out_dir / "stage1d_yearly.csv", encoding="utf-8-sig")
    print("\n=== 연도별 ===")
    print(yearly.to_string())

    lcns = linked["LCNS_NO"].astype(str).str.strip()
    print("\n회수 데이터 인허가번호(LCNS_NO) 기재율: %.1f%%"
          % ((lcns.str.len() > 0).mean() * 100))
    print("HACCP 인증 데이터 인허가번호 필드: 없음 (보유 필드:", ", ".join(haccp.columns), ")")
    print(f"\n저장 완료: {out_dir}/stage1d_*.csv")


if __name__ == "__main__":
    main()
