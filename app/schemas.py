"""Contrato de entrada/saída da API (Pydantic)."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerInput(BaseModel):
    """Dados de um cliente (mesmas colunas da base, sem CustomerID e sem Churn).

    Campos numéricos opcionais podem vir nulos: o pipeline os imputa com a
    mediana aprendida no treino. Rótulos alternativos ("Phone", "CC", "COD",
    "Mobile") são aceitos e unificados pelo pipeline.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Tenure": 2,
                "PreferredLoginDevice": "Mobile Phone",
                "CityTier": 3,
                "WarehouseToHome": 14,
                "PreferredPaymentMode": "Cash on Delivery",
                "Gender": "Male",
                "HourSpendOnApp": 3,
                "NumberOfDeviceRegistered": 4,
                "PreferedOrderCat": "Mobile Phone",
                "SatisfactionScore": 3,
                "MaritalStatus": "Single",
                "NumberOfAddress": 5,
                "Complain": 1,
                "OrderAmountHikeFromlastYear": 12,
                "CouponUsed": 1,
                "OrderCount": 2,
                "DaySinceLastOrder": 3,
                "CashbackAmount": 130,
            }
        }
    )

    Tenure: Optional[float] = Field(None, ge=0, le=120, description="Meses como cliente")
    PreferredLoginDevice: Literal["Mobile Phone", "Phone", "Computer"]
    CityTier: int = Field(..., ge=1, le=3, description="Nível da cidade (1 a 3)")
    WarehouseToHome: Optional[float] = Field(None, ge=0, le=500, description="Distância armazém-casa")
    PreferredPaymentMode: Literal[
        "Debit Card", "Credit Card", "CC", "UPI", "E wallet", "Cash on Delivery", "COD"
    ]
    Gender: Literal["Female", "Male"]
    HourSpendOnApp: Optional[float] = Field(None, ge=0, le=24, description="Horas diárias no app")
    NumberOfDeviceRegistered: int = Field(..., ge=1, le=20)
    PreferedOrderCat: Literal["Laptop & Accessory", "Mobile Phone", "Mobile", "Fashion", "Grocery", "Others"]
    SatisfactionScore: int = Field(..., ge=1, le=5)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    NumberOfAddress: int = Field(..., ge=1, le=50)
    Complain: int = Field(..., ge=0, le=1, description="1 se reclamou no último mês")
    OrderAmountHikeFromlastYear: Optional[float] = Field(None, ge=0, le=100)
    CouponUsed: Optional[float] = Field(None, ge=0, le=100)
    OrderCount: Optional[float] = Field(None, ge=0, le=500)
    DaySinceLastOrder: Optional[float] = Field(None, ge=0, le=1000)
    CashbackAmount: float = Field(..., ge=0, le=10000)


class PredictionOutput(BaseModel):
    probabilidade_churn: float = Field(..., ge=0, le=1)
    churn_previsto: bool
    classificacao_risco: Literal["Baixo", "Médio", "Alto"]
    acao_recomendada: str
    threshold_utilizado: float


class HealthOutput(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    threshold: Optional[float] = None
