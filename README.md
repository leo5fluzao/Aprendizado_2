# EEL891 —  Preditor de Preços de Imóveis

Projeto da disciplina EEL891 (Introdução ao Aprendizado de Máquina) — UFRJ — 2026-2

## Objetivo

Construir um regressor para prever o preço de venda de imóveis (preco), avaliado por RMSPE, usando dados históricos de 4.683 imóveis de treino (e 2.001 de teste) com características físicas, localização e diferenciais de infraestrutura.

## Competição Kaggle 
`eel-891-2026-02-trabalho-1` *https://www.kaggle.com/competitions/eel-891-2026-02-trabalho-2*


## Estrutura

```text
data/        -> Dados CSV e dicionário de dados
src/         -> Códigos Python do projeto
submissions/ -> Arquivos de submissão ao Kaggle
```

## Como executar

```bash
# 1. Instalar dependências
pip install pandas numpy scikit-learn catboost lightgbm xgboost openpyxl

# 2. (Opcional) Executar análise exploratória e Adversarial Validation
python -m src.eda

# 3. Executar os modelos e gerar as submissões em submissions/
python -m src.train_stacking_v3
python -m src.train_ensemble_v4
```

## Tecnologias

* Python 3
* Pandas, NumPy, Scikit-learn
* CatBoost / LightGBM / XGBoost
