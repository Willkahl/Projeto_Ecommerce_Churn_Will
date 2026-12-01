"""Testes da API e da feature engineering. Executar: pytest -q"""
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.config import NEW_FEATURE
from src.features import add_cashback_por_pedido

PAYLOAD = {
    "Tenure": 1, "PreferredLoginDevice": "Mobile Phone", "CityTier": 3, "WarehouseToHome": 14,
    "PreferredPaymentMode": "Cash on Delivery", "Gender": "Male", "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 4, "PreferedOrderCat": "Mobile Phone", "SatisfactionScore": 3,
    "MaritalStatus": "Single", "NumberOfAddress": 5, "Complain": 1,
    "OrderAmountHikeFromlastYear": 12, "CouponUsed": 1, "OrderCount": 2,
    "DaySinceLastOrder": 3, "CashbackAmount": 130,
}


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok():
    with TestClient(app) as client:
        r = client.post("/predict", json=PAYLOAD)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["probabilidade_churn"] <= 1
        assert body["classificacao_risco"] in {"Baixo", "Médio", "Alto"}
        assert body["acao_recomendada"]


def test_predict_accepts_nulls_and_zero_orders():
    with TestClient(app) as client:
        r = client.post("/predict", json={**PAYLOAD, "Tenure": None, "OrderCount": 0})
        assert r.status_code == 200


def test_predict_validation_error():
    with TestClient(app) as client:
        assert client.post("/predict", json={**PAYLOAD, "SatisfactionScore": 9}).status_code == 422
        assert client.post("/predict", json={**PAYLOAD, "Gender": "X"}).status_code == 422


def test_feature_division_by_zero():
    out = add_cashback_por_pedido(pd.DataFrame({"CashbackAmount": [100, 100, 100], "OrderCount": [4, 0, np.nan]}))
    assert out[NEW_FEATURE].tolist() == [25.0, 0.0, 0.0]
