"""Configurações centrais do projeto (colunas, semente e premissas de custo)."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "E_Commerce_Dataset.csv"
MODEL_PATH = ROOT_DIR / "models" / "churn_pipeline.joblib"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

RANDOM_STATE = 42
TARGET = "Churn"
ID_COL = "CustomerID"

# Colunas numéricas brutas (as que possuem nulos serão imputadas pela mediana no Pipeline)
NUMERIC_RAW = [
    "Tenure",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]
CATEGORICAL = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]
RAW_FEATURES = NUMERIC_RAW + CATEGORICAL

# Nova feature (Fase 3)
NEW_FEATURE = "cashback_por_pedido"
NUMERIC_MODEL = NUMERIC_RAW + [NEW_FEATURE]

# Colunas contínuas/contagens sujeitas a winsorização (apenas para KNN)
CLIP_COLS = [
    "Tenure",
    "WarehouseToHome",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

# ---------------------------------------------------------------------------
# PREMISSAS FINANCEIRAS (Fase 6) - AJUSTE com números reais da operação.
# O dataset não traz valores monetários; estes valores são hipóteses explícitas.
# ---------------------------------------------------------------------------
CUSTO_FP = 20.0   # R$: cupom de desconto dado a quem NÃO sairia (Falso Positivo)
CUSTO_FN = 200.0  # R$: margem/LTV perdido de um cliente que saiu sem ação (Falso Negativo)
