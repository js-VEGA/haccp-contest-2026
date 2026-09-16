# HACCP 공공데이터 경진대회 — Stage 1 인과분석 설계 (정찰 확정판)

**작성일**: 2026-09-16
**마감**: 2026-09-30 (D-14)
**제출물**: 아이디어 기획서 (hwpx, 데이터 분석 부문)

## 0. 배경

원안(`HACCP_PROJECT_HANDOFF.md`)은 "시군구×연도 패널에서 인증률 증가 → 식중독 감소"를
DiD로 추정하는 설계였다. 브레인스토밍과 실제 API 정찰을 통해 이 설계에 두 가지 근본
문제가 있음을 확인했고, 정찰 결과로 확정된 데이터 현실에 맞춰 설계를 재조정했다.

### 원안의 문제
1. **인과경로 단절**: HACCP 인증업체(주로 제조업)와 식중독 발생지(주로 음식점·급식소)의
   단위가 다르고, 제조업체 제품은 전국 유통되므로 지역 단위 SUTVA를 위반한다.
2. **처치 내생성**: "인증률 5%p 증가 지역 = 처치군" 정의는 무작위가 아니다.

### 정찰로 확인된 데이터 현실 (이것이 최종 설계를 결정한다)
- 식중독 데이터(I2848)는 **시도 단위까지만** 제공된다(시군구 불가) — 원안 문서의 우려가
  사실로 확인됨.
- HACCP 인증업체 데이터는 **업체명 기반**(사업자번호 등 고유 식별자 없음)이지만 **2003~2026년
  23년치**가 조밀하게 존재한다.
- 업체 단위 결과변수 후보였던 회수·판매중지(I0490)는 **2024~2026년만 조밀**하고 그 이전은
  희소하다(현재 게시 중인 공고만 노출되는 롤링 게시판으로 추정) — 다년간 업체 단위 event
  study의 전제가 무너진다.
- 부적합판정(`PrsecImproptFoodInfoService04`)은 개인 농가의 농산물 잔류농약 위반이 대부분이며
  업체명이 마스킹(`전*복`)되어 있어 HACCP 업체와 모집단이 다르고 조인도 불가능 — **제외**.

## 1. 최종 설계: 이중 구조 (시도 단위 주분석 + 업체 단위 보강근거)

### 1-A. 주분석 — 시도×연도 패널 DiD (식중독)

- **결과변수 Y**: 시도 인구 10만명당 식중독 발생건수/환자수 (I2848, 2002~2026)
- **처치변수 Treat×Post**: 시도별 HACCP 인증률(HACCP 업체 데이터에서 시도별 집계 ÷
  전국일반음식점 데이터의 시도별 총 식품업체수) 급증 시점
- **모델**: `PanelOLS` 고정효과 (시도 FE + 연도 FE), 카운트 데이터 특성상
  **Poisson/Negative Binomial** 병행 (I2848 연도별 관측치 중 상당수가 0에 가까운
  zero-inflation 특성 확인됨)
- **강건성 검증**: Parallel Trends 시각화, Placebo test, threshold 민감도 분석
- **한계 명시**: 시도 단위라 SUTVA 우려가 완전히 해소되지는 않음 — 이를 보강하는 것이 1-B.

### 1-B. 보강근거 — 업체 단위 매칭비교 (2024~2026 한정)

- **비교 대상**: HACCP 인증업체 vs 유사 특성(지역·업종·규모) 미인증업체
- **결과**: 2024~2026 기간 회수·판매중지(I0490) 발생 여부/건수
- **방법**: PSM (지역, 업종코드, 사업 형태로 매칭) 후 발생률 비교
- **역할**: 인과추정이 아니라 "인증업체가 실제로 위반이 적은가"를 보여주는 미시적
  교차검증 증거. 기획서 2-3(분석기법) 및 3-1(기대효과)에서 1-A를 뒷받침하는 보조 자료로 사용.
- **조인 방법**: 업체명 정확매칭 우선 → 실패 시 법인표기 정규화(`(주)`/`주식회사` 등 제거
  후 재매칭) → 그래도 실패하는 잔여는 지역(시도·시군구) 일치로 대체 확인. 조인율 자체를
  기획서에 투명하게 보고한다 (예: "정확매칭 N건, 정규화매칭 M건, 매칭실패 K건").

### 폐기된 대안
- 업체 단위 다년간 staggered DiD/event study: 결과변수 히스토리 부족(사실상 2.5년)으로
  기각.
- 부적합판정(Service04) 활용: 모집단 불일치(개인 농가) + 성명 마스킹으로 기각.
- Stage 2(Causal Forest)/Stage 3(LP 최적화)는 원안대로 **기획서에는 방법론 설계로만
  제시**하고 실측하지 않는다 (사용자 확정 사항).

## 2. 확정된 데이터 소스 명세 (정찰로 검증됨)

| # | 데이터 | 포털 | 서비스ID/오퍼레이션 | 인증 | 상태 |
|---|---|---|---|---|---|
| 1 | HACCP 인증업체정보 | data.go.kr | `B553748/CertCompanyListService2/getCertCompanyListService2` | `DATA_GO_KR_API_KEY` | ✅ 확인됨, 41,080건 |
| 2 | 식중독 발생지역별정보 | foodsafetykorea | `I2848` | `FOODSAFETYKOREA_API_KEY` | ✅ 확인됨, 2,806건 |
| 3 | 회수·판매중지 정보 | foodsafetykorea | `I0490` | `FOODSAFETYKOREA_API_KEY` | ✅ 확인됨, 377건 (2024~26 조밀) |
| 4 | 전국일반음식점(분모용) | localdata.go.kr | CSV/XLSX 다운로드 | 불필요 | 미착수 |
| 5 | 기상관측 | data.kma.go.kr | API | `KMA_API_KEY` (미발급) | 미착수 |
| 6 | 인구통계 | kosis.kr | XLSX 다운로드 | 불필요 | 미착수 |

### 2.1 HACCP 인증업체정보 응답 필드 (CertCompanyListService2)
```
businessitemNm, businesstype, issueenddate, companykind, productGb(축산물/식품),
businessitem, rnum, issuedate, area1(시도), company(업체명), area2(시군구),
companykindNm(제조,가공/유통,판매,조리 등), appointno(인증번호), businesstypeNm
```
- 페이지네이션: `numOfRows` 최대 100 (1000 요청 시 `LIMITED_OF_DATA_EXCEEDS_ERROR`)
- 응답구조: `{"body": {"items": [{"item": {...}}, ...], "totalCount": N}}`
- 업체명 중복 있음 (한 업체가 품목·업종별로 여러 행) → 집계 시 dedup 로직 필요

### 2.2 식중독 발생지역별정보 응답 필드 (I2848)
```
OCCRNC_YEAR, OCCRNC_MM, PATNT_CNT(환자수), OCCRNC_CNT(발생건수), OCCRNC_AREA(시도)
```
- 응답구조: `{"I2848": {"total_count": N, "row": [...], "RESULT": {...}}}`
- **발생 건이 있는 월만 행이 존재** — 0건인 시도×월 조합은 응답에 없음. 패널 구축 시
  전체 시도×연도(또는 월) 그리드를 만들고 0으로 채워야 함.
- `OCCRNC_AREA` 값 목록: 서울/부산/대구/인천/광주/대전/울산/세종/경기/강원/충북/충남/
  전북/전남/경북/경남/제주 + `전남광주`(통합 표기 존재) + `불명`(전처리 시 별도 처리 필요)

### 2.3 회수·판매중지정보 응답 필드 (I0490)
```
RTRVLPLANDOC_RTRVLMTHD(회수방법), PRDLST_CD, RTRVLPRVNS(회수사유), FRMLCUNIT,
PRDLST_REPORT_NO, CRET_DTM(등록일시), LCNS_NO(인허가번호), DISTBTMLMT(소비기한),
PRDLST_TYPE(가공식품/축산물/건강기능식품/농산물/기구용기포장/주류 등), ADDR(시도+시군구),
BRCDNO, IMG_FILE_PATH, MNFDT(제조일자), PRDTNM(제품명), PRDLST_CD_NM, TELNO,
BSSHNM(업체명, 마스킹 없음), RTRVLDSUSE_SEQ, RTRVL_GRDCD_NM(등급)
```
- 응답구조: `{"I0490": {"total_count": N, "row": [...], "RESULT": {...}}}`
- **활용신청 필요**: data.go.kr 키와 별개로 foodsafetykorea에서 서비스별 개별 활용신청
  필요 (미신청 시 `INFO-110`)

### 2.4 API 공통 주의사항
- data.go.kr: `ServiceKey`는 URL-decode된 값을 그대로 params에 넣을 것 (encoding된
  `%2F`, `%3D` 형태를 그대로 넣으면 이중인코딩되어 `NO_OPENAPI_SERVICE_ERROR` 발생)
- data.go.kr 에러 구분: `NO_OPENAPI_SERVICE_ERROR`(오퍼레이션명 틀림) vs
  `SERVICE_KEY_IS_NOT_REGISTERED_ERROR`(해당 서비스 미신청)
- foodsafetykorea 에러 구분: `ERROR-310`(존재하지 않는 서비스ID) vs
  `INFO-110`(키는 유효하나 해당 서비스 미신청)
- foodsafetykorea 요청 형식: `openapi.foodsafetykorea.go.kr/api/{키}/{서비스ID}/json/{시작}/{끝}`
  (json 대신 xml/file 가능, file은 바이너리라 지양)

## 3. 남은 미착수 데이터 (2-A, 2-C 항목)

- **전국일반음식점(분모)**: 시도별 총 식품업체수가 있어야 인증률(cert_rate) 계산 가능.
  localdata.go.kr에서 CSV 다운로드 필요 (API 아님, 별도 확인 필요).
- **기상 데이터**: `KMA_API_KEY` 미발급. Stage 1 통제변수용이나 시도 단위 월평균이면
  기상청 기존 통계자료 다운로드로 대체 가능 — API 발급이 늦어지면 이 경로로 전환.
- **인구통계(KOSIS)**: 시도별 인구수·고령비율. XLSX 다운로드, API 불필요.

이 세 가지는 정찰 우선순위가 낮아 이번 스파이크에서 확인하지 않았다. 다음 단계(수집
스크립트 작성) 착수 시 병행 확인한다.

## 4. 수정된 2주 일정

| 일차 | 작업 | 산출물 |
|---|---|---|
| D-14 (오늘) | 정찰 완료, 설계 확정 | 본 문서 |
| D-13~12 | 전량 수집 스크립트 작성·실행 (HACCP, 식중독, 회수) + 로컬데이터/기상/인구 확보 | `data/raw/` 전체, `01_data_collection.ipynb` |
| D-11~10 | 시도×연도 패널 구축 (1-A용) + 업체×2024-26 매칭용 테이블 (1-B용) | `panel_sido_year.parquet`, `company_recall_2024_26.parquet` |
| D-9 | EDA — 분포, zero-inflation 확인, parallel trends 예비 확인 | `03_eda.ipynb`, Fig.1~2 |
| D-8~7 | **1-A 실행**: PanelOLS DiD + Poisson/NegBin, 강건성 검증 | `04_stage1a_did.ipynb`, Fig.3~4 |
| D-6~5 | **1-B 실행**: PSM 매칭, 업체명 조인, 발생률 비교 | `05_stage1b_matching.ipynb`, 조인율 리포트 |
| D-4~3 | Stage 2·3 설계안 정리(실측 아님) + 그래프 취합 | 방법론 슬라이드/문구 |
| D-2 | 기획서(hwpx) 작성 | `outputs/report/기획서.hwpx` |
| D-1 | 최종 검수(수치 3회 교차검증), 제출 | 제출 완료 |

## 5. 리스크 (갱신)

| 리스크 | 대응 |
|---|---|
| 업체명 조인율이 낮음 (법인표기 차이) | 정규화 매칭 단계 추가, 조인율을 정직하게 기획서에 보고 |
| I0490 이 실제로는 롤링 게시판이라 2024~26 이전 자료가 전혀 없음 | 1-B는 애초에 이 기간만 쓰도록 설계됨 — 추가 리스크 아님, 단 표본 수(377건) 부족 시 PSM 대신 단순 기술통계 비교로 축소 |
| 전국일반음식점 데이터 용량/형식 문제 | 시도 단위로만 집계해도 충분(패널 단위가 시도이므로), 시군구 세분화 불필요 |
| 식중독 zero-inflation | NegBin 우선, Poisson 병행 비교 |
| Parallel Trends 불충족 | Placebo test, 필요 시 Synthetic Control 대체 |
| KMA_API_KEY 미발급 지연 | 기상청 통계자료 다운로드로 대체 (API 불필요) |
