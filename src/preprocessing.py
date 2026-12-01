"""Limpeza estateless, winsorização aprendida no treino e construção do Pipeline."""
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL, CLIP_COLS, ID_COL, NUMERIC_MODEL, NUMERIC_RAW, RANDOM_STATE, TARGET,
)
from src.features import add_cashback_por_pedido

# Rótulos redundantes na base (mesma categoria escrita de formas diferentes)
CATEGORY_MAP = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza SEM estatística aprendida (segura antes do split):
    remove ID/alvo, tira espaços e unifica rótulos equivalentes."""
    out = df.drop(columns=[c for c in (ID_COL, TARGET) if c in df.columns]).copy()
    for col in CATEGORICAL:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()
    for col, mapping in CATEGORY_MAP.items():
        if col in out.columns:
            out[col] = out[col].replace(mapping)
    return out


class IQRClipper(BaseEstimator, TransformerMixin):
    """Winsorização pela regra IQR com limites aprendidos APENAS no treino."""

    def __init__(self, columns=None, factor=1.5):
        self.columns = columns
        self.factor = factor

    def fit(self, X, y=None):
        self.bounds_ = {}
        for col in self.columns:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        X = X.copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].clip(lower=low, upper=high)
        return X


def build_pipeline(estimator, scale=False, clip=False, smote=False) -> Pipeline:
    """Pipeline completo: limpeza -> imputação -> (clip) -> feature -> encode/scale
    -> (SMOTE só no fit) -> estimador. Todo fit ocorre apenas no treino."""
    impute = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC_RAW)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    encode = ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", NUMERIC_MODEL),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )

    steps = [
        ("clean", FunctionTransformer(clean_raw)),
        ("impute", impute),
    ]
    if clip:
        steps.append(("clip", IQRClipper(columns=CLIP_COLS)))
    steps += [
        ("features", FunctionTransformer(add_cashback_por_pedido)),
        ("encode", encode),
    ]
    if smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return Pipeline(steps)
