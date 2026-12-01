"""Engenharia de atributos reutilizável (idêntica no treino e na API)."""
import numpy as np
import pandas as pd

from src.config import NEW_FEATURE


def add_cashback_por_pedido(df: pd.DataFrame) -> pd.DataFrame:
    """Cria ``cashback_por_pedido = CashbackAmount / OrderCount``.

    Deve ser aplicada DEPOIS da imputação de nulos. A divisão é protegida:
    se ``OrderCount <= 0`` (ou ainda nulo), o resultado é 0.0, evitando
    ``inf``/``NaN`` e erros em produção.
    """
    out = df.copy()
    cashback = pd.to_numeric(out["CashbackAmount"], errors="coerce").to_numpy(dtype=float)
    orders = pd.to_numeric(out["OrderCount"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(orders) & (orders > 0) & np.isfinite(cashback)
    result = np.zeros(len(out), dtype=float)
    np.divide(cashback, orders, out=result, where=valid)
    out[NEW_FEATURE] = result
    return out
