"""API REST (FastAPI) para previsão de churn em e-commerce.

Executar na raiz do projeto:  uvicorn app.main:app --reload
"""
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerInput, HealthOutput, PredictionOutput
from src.config import MODEL_PATH

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o artefato .joblib uma única vez, na inicialização."""
    if MODEL_PATH.exists():
        state["artifact"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="API de Predição de Churn - E-commerce",
    description="Recebe dados de um cliente e devolve a probabilidade de abandono, "
    "a classificação de risco e a ação de retenção recomendada.",
    version="1.0.0",
    lifespan=lifespan,
)


def classify(prob: float, threshold: float) -> tuple[str, str]:
    """Faixas de risco derivadas do threshold calibrado financeiramente."""
    if prob >= threshold:
        return "Alto", "Disparar campanha de retenção imediata (cupom/cashback personalizado)."
    if prob >= threshold / 2:
        return "Médio", "Incluir na régua de relacionamento e monitorar; sem desconto agressivo."
    return "Baixo", "Nenhuma ação de retenção; manter o fluxo normal de comunicação."


@app.get("/health", response_model=HealthOutput, tags=["Monitoramento"])
def health():
    artifact = state.get("artifact")
    return HealthOutput(
        status="ok" if artifact else "degraded",
        model_loaded=artifact is not None,
        model_name=artifact["model_name"] if artifact else None,
        threshold=artifact["threshold"] if artifact else None,
    )


@app.post("/predict", response_model=PredictionOutput, tags=["Predição"])
def predict(customer: CustomerInput):
    artifact = state.get("artifact")
    if artifact is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")

    # Mesma ordem/nomes de colunas do treino; o pipeline aplica limpeza, imputação,
    # cashback_por_pedido (src/features.py) e encoding de forma idêntica ao treinamento.
    row = pd.DataFrame([customer.model_dump()])[artifact["raw_features"]]
    prob = float(artifact["pipeline"].predict_proba(row)[0, 1])
    threshold = float(artifact["threshold"])
    risco, acao = classify(prob, threshold)

    return PredictionOutput(
        probabilidade_churn=round(prob, 4),
        churn_previsto=prob >= threshold,
        classificacao_risco=risco,
        acao_recomendada=acao,
        threshold_utilizado=threshold,
    )
