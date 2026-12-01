# 🛒 Previsão de Churn em E-commerce (Opção B)

Projeto Avaliativo — **SCTEC Aperfeiçoar · Integração de IA com Dados T2**.
Solução preditiva de ponta a ponta: EDA → limpeza → *feature engineering* → pipeline sem vazamento → modelagem/overfitting → decisão financeira (threshold) → **API REST em FastAPI**.

## 1. Contexto e objetivo de negócio

Uma plataforma de e-commerce quer identificar **clientes prestes a abandonar o aplicativo** (`Churn = 1`) para disparar campanhas preventivas de retenção (cupom/cashback).

**Qual erro custa mais?**

| Erro | O que acontece | Custo assumido |
|---|---|---|
| **Falso Positivo (FP)** | cupom para quem continuaria comprando | **R$ 20** |
| **Falso Negativo (FN)** | cliente sai sem nenhuma tentativa de retenção | **R$ 200** |

Perder o cliente custa ~**10×** mais que um cupom desperdiçado. Portanto o modelo deve priorizar **Recall**, e o ponto de corte (*threshold*) é calibrado pelo **custo total**, não pelo padrão 0,50.
> ⚠️ A base não possui valores em R$: os custos são **hipóteses explícitas** e editáveis em `src/config.py` (há análise de sensibilidade no notebook).

## 2. Estrutura do repositório

```
├── app/
│   ├── main.py            # FastAPI: GET /health e POST /predict
│   └── schemas.py         # contratos Pydantic (entrada/saída)
├── data/raw/E_Commerce_Dataset.csv
├── models/churn_pipeline.joblib   # pipeline campeão + threshold
├── notebooks/projeto_churn_ecommerce.ipynb   # Fases 1–6 (executado)
├── reports/figures/       # gráficos gerados
├── src/
│   ├── config.py          # colunas, semente, premissas de custo
│   ├── features.py        # cashback_por_pedido (função reutilizável)
│   └── preprocessing.py   # limpeza, IQRClipper e build_pipeline
├── tests/test_api.py
└── requirements.txt
```

## 3. Principais descobertas da EDA

- **Base:** 5.630 linhas × 20 colunas; alvo **desbalanceado** (16,8% de churn).
- **Tenure** (tempo de casa) é o sinal mais forte (r = −0,35): clientes com 0–3 meses têm churn de 36–54%, contra ~5–6% após 6 meses.
- **Reclamação** (`Complain`) quase triplica o risco (31,7% vs 10,9%); também pesam `DaySinceLastOrder`, `CashbackAmount`.
- Churn mais alto entre **solteiros** (26,7%), categoria **Mobile Phone** (27,4%) e pagamento **Cash on Delivery** (24,9%).
- **Qualidade:** 7 colunas numéricas com 4–6% de nulos; rótulos redundantes (`Phone`/`Mobile Phone`, `CC`/`Credit Card`, `COD`/`Cash on Delivery`, `Mobile`/`Mobile Phone`); e **557 registros duplicados** (idênticos em tudo, exceto o `CustomerID`), removidos → **5.073 linhas** (churn 16,6%).

| Alvo | Correlações | Categorias |
|---|---|---|
| ![alvo](reports/figures/01_alvo_desbalanceado.png) | ![corr](reports/figures/03_matriz_correlacao.png) | ![cat](reports/figures/04_churn_por_categoria.png) |

## 4. Dicionário de dados (atualizado)

| Coluna | Tipo | Descrição |
|---|---|---|
| `CustomerID` | id | Identificador (descartado do modelo) |
| `Churn` | alvo | 1 = abandonou, 0 = permaneceu |
| `Tenure` | num | Meses como cliente |
| `PreferredLoginDevice` | cat | Dispositivo de login preferido |
| `CityTier` | num (ordinal) | Nível da cidade (1–3) |
| `WarehouseToHome` | num | Distância armazém → residência |
| `PreferredPaymentMode` | cat | Forma de pagamento preferida |
| `Gender` | cat | Gênero |
| `HourSpendOnApp` | num | Horas diárias no app |
| `NumberOfDeviceRegistered` | num | Dispositivos cadastrados |
| `PreferedOrderCat` | cat | Categoria de pedido preferida |
| `SatisfactionScore` | num | Nota de satisfação (1–5) |
| `MaritalStatus` | cat | Estado civil |
| `NumberOfAddress` | num | Endereços cadastrados |
| `Complain` | bin | 1 = reclamou no último mês |
| `OrderAmountHikeFromlastYear` | num | % de aumento no valor dos pedidos vs. ano anterior |
| `CouponUsed` | num | Cupons usados no último mês |
| `OrderCount` | num | Pedidos no último mês |
| `DaySinceLastOrder` | num | Dias desde o último pedido |
| `CashbackAmount` | num | Cashback médio recebido |
| **`cashback_por_pedido`** ⭐ | **num (nova)** | **`CashbackAmount / OrderCount`**, calculada após a imputação e com divisão protegida (se `OrderCount ≤ 0` → 0). Função em `src/features.py`. |

## 5. Decisões de limpeza (justificadas no notebook)

- **Duplicadas:** removidas (inflam pesos e, caindo em treino e teste, vazam informação).
- **Nulos → mediana** (aprendida **só no treino**): colunas assimétricas (`CouponUsed` skew 2,5; `OrderCount` 2,1) distorceriam a média.
- **Outliers → mantidos** (são valores plausíveis; árvores são robustas). Para o **KNN**, winsorização IQR aprendida no treino (`IQRClipper`), pois distância é sensível a extremos.

## 6. Pipeline sem vazamento (*Zero Data Leakage*)

`train_test_split(test_size=0.20, stratify=y)` **antes** de qualquer estatística. Depois, tudo dentro de um `Pipeline`:

`limpeza de rótulos → imputação (mediana) → [IQRClipper*] → cashback_por_pedido → ColumnTransformer (StandardScaler* + OneHotEncoder(handle_unknown="ignore")) → [SMOTE*] → modelo`

\* só no KNN. Balanceamento **apenas no treino**: `class_weight="balanced_subsample"` (Random Forest) e SMOTE dentro do pipeline (KNN, atua só no `fit`, inclusive nos folds da validação cruzada).

## 7. Modelagem e diagnóstico de overfitting

Duas famílias × 6 níveis de complexidade, avaliadas em **Treino, Validação Cruzada (5 folds) e Teste**.

![overfitting](reports/figures/06_overfitting.png)

| Modelo (melhor de cada família, por F1 na CV) | F1 treino | F1 CV | F1 teste | ROC-AUC teste |
|---|---|---|---|---|
| KNN (`n_neighbors=1`) | 1,000 | 0,825 | 0,836 | 0,933 |
| Random Forest (`max_depth=15`) | 1,000 | 0,804 | 0,884 | 0,984 |

- **Random Forest:** `max_depth` 2–6 = subajuste; **overfitting começa em 10** (treino 0,95 vs CV 0,80); ≥ 15 memoriza totalmente (treino 1,00) e a CV estagna (platô 10–15).
- **KNN:** k pequeno memoriza (treino 1,00); k grande subajusta. O melhor k=1 indica perfis de clientes muito parecidos, mas devolve só probabilidades 0/1.

## 8. Veredito: modelo em produção

| Modelo | Threshold | FP | FN | Recall | Precisão | Custo (teste) |
|---|---|---|---|---|---|---|
| KNN (k=1) | n/a (0/1) | 48 | 13 | 0,923 | 0,764 | R$ 3.560 |
| Random Forest | 0,50 | 5 | 31 | 0,815 | 0,965 | R$ 6.300 |
| **Random Forest** | **0,19** | 84 | 7 | **0,958** | 0,657 | **R$ 3.080** |

**Vai para produção: Random Forest (`max_depth=15`) com threshold = 0,19.** Menor custo (CV e teste), maior Recall, ROC-AUC 0,984 e probabilidades contínuas (permitem faixas de risco). Baixar o threshold de 0,50 para 0,19 reduziu o custo em ~51%. Frente aos baselines (1.015 clientes de teste): **−90,8%** vs. não fazer nada e **−81,8%** vs. dar cupom a todos.

![custo](reports/figures/07_custo_threshold.png)
![matrizes](reports/figures/08_matrizes_confusao.png)

## 9. Como instalar e rodar a API

Pré-requisito: Python 3.10+.

```bash
git clone <URL-DO-REPOSITORIO> && cd <PASTA>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (opcional) reproduzir o treinamento e regenerar models/churn_pipeline.joblib
jupyter nbconvert --to notebook --execute --inplace notebooks/projeto_churn_ecommerce.ipynb

# subir a API (execute na RAIZ do projeto)
uvicorn app.main:app --reload
```

- Swagger UI: <http://127.0.0.1:8000/docs> · Health: <http://127.0.0.1:8000/health>
- Testes: `pytest -q`

**Exemplo de requisição `POST /predict`:**

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "Tenure": 1, "PreferredLoginDevice": "Mobile Phone", "CityTier": 3, "WarehouseToHome": 14,
  "PreferredPaymentMode": "Cash on Delivery", "Gender": "Male", "HourSpendOnApp": 3,
  "NumberOfDeviceRegistered": 4, "PreferedOrderCat": "Mobile Phone", "SatisfactionScore": 3,
  "MaritalStatus": "Single", "NumberOfAddress": 5, "Complain": 1,
  "OrderAmountHikeFromlastYear": 12, "CouponUsed": 1, "OrderCount": 2,
  "DaySinceLastOrder": 3, "CashbackAmount": 130}'
```

```json
{
  "probabilidade_churn": 0.7856,
  "churn_previsto": true,
  "classificacao_risco": "Alto",
  "acao_recomendada": "Disparar campanha de retenção imediata (cupom/cashback personalizado).",
  "threshold_utilizado": 0.19
}
```

Faixas de risco: **Alto** (prob ≥ threshold) · **Médio** (≥ threshold/2) · **Baixo** (demais). Campos numéricos opcionais podem ser `null` (o pipeline imputa pela mediana do treino) e entradas inválidas retornam `422`.

## 10. Limitações

- Os custos de FP/FN são hipóteses; com dados reais da operação, ajustar `src/config.py` e reexecutar.
- O conjunto de teste tem ~168 churns: as métricas têm margem de incerteza (a CV é a estimativa mais conservadora).
- Podem restar clientes "quase duplicados" (não idênticos), o que favorece modelos que memorizam.
- O efeito real do cupom na retenção deve ser validado com teste A/B.
