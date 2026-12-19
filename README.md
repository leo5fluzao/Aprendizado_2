# EEL891 — Classificador de Aprovação de Crédito

Projeto da disciplina EEL891 (Introdução ao Aprendizado de Máquina) — UFRJ — 2026-2

## Objetivo

Construir um classificador binário para prever se um solicitante de crédito será bom pagador (`inadimplente = 0`) ou ficará inadimplente (`inadimplente = 1`), usando dados históricos de 20.000 solicitações.

## Competição Kaggle 
`eel-891-2026-02-trabalho-1` *https://www.kaggle.com/competitions/eel-891-2026-02-trabalho-1-edicao-2/overview*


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
