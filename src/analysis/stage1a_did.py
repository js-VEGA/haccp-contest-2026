"""Stage 1-A: 시도x연도 패널 Poisson/NegBin DiD.

statsmodels.api 를 통째로 임포트하지 않는다 (Global Constraints 참고) —
필요한 GLM 서브모듈만 직접 임포트한다.
"""
import numpy as np
import pandas as pd
from statsmodels.genmod.families import NegativeBinomial, Poisson
from statsmodels.genmod.generalized_linear_model import GLM

TREATMENT_THRESHOLD = 0.05  # 전년대비 인증업체수 5% 이상 증가 = 처치 (EDA 후 조정 가능)


def add_treatment_flag(panel: pd.DataFrame, threshold: float = TREATMENT_THRESHOLD) -> pd.DataFrame:
    df = panel.copy()
    df["treated"] = (df["haccp_growth_rate"] >= threshold).astype(int)
    df.loc[df["haccp_growth_rate"].isna(), "treated"] = 0
    return df


def build_design_matrix(panel: pd.DataFrame):
    df = add_treatment_flag(panel)
    sido_dummies = pd.get_dummies(df["sido"], prefix="sido", drop_first=True)
    year_dummies = pd.get_dummies(df["year"], prefix="year", drop_first=True)
    X = pd.concat([df[["treated"]], sido_dummies, year_dummies], axis=1).astype(float)
    X.insert(0, "const", 1.0)
    y = df["patients"].astype(float)
    return X, y


def fit_poisson(panel: pd.DataFrame):
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=Poisson()).fit()


def fit_negative_binomial(panel: pd.DataFrame):
    X, y = build_design_matrix(panel)
    return GLM(y, X, family=NegativeBinomial()).fit()


def treatment_effect_summary(result) -> dict:
    coef = result.params["treated"]
    ci_low, ci_high = result.conf_int().loc["treated"]
    return {
        "coef": float(coef),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "pvalue": float(result.pvalues["treated"]),
        "irr": float(np.exp(coef)),
    }
