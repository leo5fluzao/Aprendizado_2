# Se quiser instalar o CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost não encontrado — usando HistGradientBoosting + ExtraTrees no ensemble.")

warnings.filterwarnings("ignore")

# 1. CARREGAMENTO E MÉTRICA OFICIAL (RMSPE)
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

def rmspe(y_true, y_pred):
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def optimal_rmspe_multiplier(y_true, y_pred):
    """Fator analítico c* que minimiza sum(((y - c*y_hat)/y)^2)."""
    r = y_pred / y_true
    return np.sum(r) / np.sum(r ** 2)

# Máscara de limpeza (remove apenas os 4 erros extremos de cadastro no treino)
clean_mask = (train["preco"] >= 50_000) & (train["preco"] <= 10_000_000)

# Chaves de equivalência (do mais específico para o mais amplo)
COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util", "area_extra", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util"
]

# 2. FEATURE ENGINEERING (DOMÍNIO + PARSING DE TEXTO + DENSIDADE DE PRÉDIO)
def criar_features(df_train, df_test):
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    # A) Extração de palavras-chave ocultas na coluna 'diferenciais'
    diff_lower = df["diferenciais"].fillna("nenhum").str.lower()
    extras_texto = [
        "copa", "esquina", "hidromassagem", "children care",
        "quadra de squash", "vestiario", "frente para o mar", "campo de futebol"
    ]
    for termo in extras_texto:
        df["txt_" + termo.replace(" ", "_")] = diff_lower.str.contains(termo, regex=False).astype(int)

    df["qtd_diferenciais_txt"] = np.where(
        diff_lower == "nenhum", 0, diff_lower.str.count(" e ") + diff_lower.str.count(",") + 1
    )

    # B) Métricas físicas e estruturais
    df["area_total"] = df["area_util"] + df["area_extra"]
    df["razao_area_extra"] = df["area_extra"] / (df["area_total"] + 1e-5)
    df["area_por_quarto"] = df["area_util"] / (df["quartos"] + 0.5)
    df["area_por_vaga"] = df["area_util"] / (df["vagas"] + 0.5)
    df["razao_suites"] = df["suites"] / (df["quartos"] + 1e-5)
    df["vagas_por_quarto"] = df["vagas"] / (df["quartos"] + 0.5)
    df["log_area_util"] = np.log1p(df["area_util"])
    df["log_area_total"] = np.log1p(df["area_total"])

    # C) Score de infraestrutura / lazer
    cols_lazer = [
        "churrasqueira", "estacionamento", "piscina", "playground",
        "quadra", "s_festas", "s_jogos", "s_ginastica", "sauna", "vista_mar"
    ]
    df["score_lazer"] = df[cols_lazer].sum(axis=1)
    df["luxo_interacao"] = df["vista_mar"] * df["log_area_util"]

    # D) Quantidade de unidades equivalentes no dataset completo (sinal de edifício grande)
    df["qtd_unidades_planta_exata"] = df.groupby(COLS_PLANTA_EXATA)["Id"].transform("count")
    df["qtd_unidades_planta_base"] = df.groupby(COLS_PLANTA_BASE)["Id"].transform("count")

    # E) Agregações espaciais por bairro (sem vazamento)
    bairro_stats = df.groupby("bairro").agg(
        bairro_area_mediana=("area_util", "median"),
        bairro_vagas_media=("vagas", "mean"),
        bairro_lazer_medio=("score_lazer", "mean"),
        bairro_freq=("Id", "count")
    ).reset_index()
    df = df.merge(bairro_stats, on="bairro", how="left")
    df["area_relativa_bairro"] = df["area_util"] / (df["bairro_area_mediana"] + 1e-5)

    # Codificação categórica
    cat_cols = ["tipo", "bairro", "tipo_vendedor", "diferenciais"]
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df[cat_cols] = oe.fit_transform(df[cat_cols])

    n_train = len(df_train)
    X_tr = df.iloc[:n_train].drop(columns=["Id"]).copy()
    X_te = df.iloc[n_train:].drop(columns=["Id"]).copy()
    return X_tr, X_te

X_train, X_test = criar_features(train, test)
y_train = train["preco"].values

# 3. VALIDAÇÃO CRUZADA 10-FOLD COM EQUIVALÊNCIA OUT-OF-FOLD (SEM VAZAMENTO)
N_SPLITS = 10
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(train))
oof_m3 = np.zeros(len(train))
oof_xgb = np.zeros(len(train))

oof_eq_exata = np.full(len(train), np.nan)
oof_eq_base = np.full(len(train), np.nan)

preds_lgb = np.zeros(len(test))
preds_m3 = np.zeros(len(test))
preds_xgb = np.zeros(len(test))

preco_m2_raw = train["preco"] / train["area_util"]

def calcular_lookup_equivalencia(df_ref, y_ref, cols_chave):
    """
    Calcula o preço ótimo para RMSPE dentro de grupos equivalentes:
    min sum(((y - p)/y)^2) => p* = sum(1/y) / sum(1/y^2)
    """
    aux = df_ref[cols_chave].copy()
    aux["inv_y"] = 1.0 / y_ref
    aux["inv_y2"] = 1.0 / (y_ref ** 2)
    grp = aux.groupby(cols_chave)[["inv_y", "inv_y2"]].sum()
    grp["opt_price"] = grp["inv_y"] / grp["inv_y2"]
    return grp["opt_price"]

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train)):
    tr_clean = tr_idx[clean_mask.iloc[tr_idx]]

    X_tr_f = X_train.iloc[tr_clean].copy()
    y_tr_f = y_train[tr_clean]
    z_tr_f = np.log1p(y_tr_f)

    X_va_f = X_train.iloc[va_idx].copy()
    X_te_f = X_test.copy()

    # A) Target Encoding Suavizado do Preço/m² por Bairro (Out-of-Fold)
    global_med_m2 = np.median(preco_m2_raw.iloc[tr_clean])
    temp_tr = pd.DataFrame({
        "bairro": X_tr_f["bairro"],
        "pm2": preco_m2_raw.iloc[tr_clean].values
    })
    stats_bairro = temp_tr.groupby("bairro")["pm2"].agg(["count", "median"]).reset_index()
    stats_bairro["te_bairro_pm2"] = (
        (stats_bairro["count"] * stats_bairro["median"] + 10 * global_med_m2)
        / (stats_bairro["count"] + 10)
    )
    mapa_pm2 = dict(zip(stats_bairro["bairro"], stats_bairro["te_bairro_pm2"]))

    for df_part in [X_tr_f, X_va_f, X_te_f]:
        df_part["te_bairro_pm2"] = df_part["bairro"].map(mapa_pm2).fillna(global_med_m2)
        df_part["preco_estimado_m2"] = df_part["te_bairro_pm2"] * df_part["area_util"]
        df_part["log_preco_estimado_m2"] = np.log1p(df_part["preco_estimado_m2"])

    # B) Lookup de Equivalência Out-of-Fold (calculado APENAS no treino do fold!)
    lookup_exata = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_EXATA)
    lookup_base = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_BASE)

    oof_eq_exata[va_idx] = X_va_f.set_index(COLS_PLANTA_EXATA).index.map(lookup_exata).values
    oof_eq_base[va_idx] = X_va_f.set_index(COLS_PLANTA_BASE).index.map(lookup_base).values

    for df_part in [X_va_f, X_te_f]:
        eq_ex = df_part.set_index(COLS_PLANTA_EXATA).index.map(lookup_exata).values
        eq_bs = df_part.set_index(COLS_PLANTA_BASE).index.map(lookup_base).values
        df_part["preco_eq_planta"] = np.where(~np.isnan(eq_ex), eq_ex, eq_bs)
        df_part["preco_eq_planta"] = np.where(
            ~np.isnan(df_part["preco_eq_planta"]),
            df_part["preco_eq_planta"],
            df_part["preco_estimado_m2"]
        )
        df_part["log_preco_eq_planta"] = np.log1p(df_part["preco_eq_planta"])

    # Leave-one-out no treino do fold para evitar vazamento direto do próprio alvo
    aux_tr = X_tr_f[COLS_PLANTA_BASE].copy()
    aux_tr["inv_y"] = 1.0 / y_tr_f
    aux_tr["inv_y2"] = 1.0 / (y_tr_f ** 2)
    sum_inv_y = aux_tr.groupby(COLS_PLANTA_BASE)["inv_y"].transform("sum") - aux_tr["inv_y"]
    sum_inv_y2 = aux_tr.groupby(COLS_PLANTA_BASE)["inv_y2"].transform("sum") - aux_tr["inv_y2"]
    loo_eq = np.where(sum_inv_y2 > 0, sum_inv_y / sum_inv_y2, X_tr_f["preco_estimado_m2"])
    X_tr_f["preco_eq_planta"] = loo_eq
    X_tr_f["log_preco_eq_planta"] = np.log1p(loo_eq)

    # --- Modelo 1: LightGBM ---
    model_lgb = LGBMRegressor(
        n_estimators=1500, learning_rate=0.02, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42 + fold, verbose=-1
    )
    model_lgb.fit(X_tr_f, z_tr_f)
    c_lgb = optimal_rmspe_multiplier(y_tr_f, np.expm1(model_lgb.predict(X_tr_f)))
    oof_lgb[va_idx] = c_lgb * np.expm1(model_lgb.predict(X_va_f))
    preds_lgb += (c_lgb * np.expm1(model_lgb.predict(X_te_f))) / N_SPLITS

    # --- Modelo 2: XGBoost ---
    model_xgb = XGBRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42 + fold, n_jobs=-1
    )
    model_xgb.fit(X_tr_f, z_tr_f)
    c_xgb = optimal_rmspe_multiplier(y_tr_f, np.expm1(model_xgb.predict(X_tr_f)))
    oof_xgb[va_idx] = c_xgb * np.expm1(model_xgb.predict(X_va_f))
    preds_xgb += (c_xgb * np.expm1(model_xgb.predict(X_te_f))) / N_SPLITS

    # --- Modelo 3: CatBoost (ou HistGradientBoosting + ExtraTrees) ---
    if HAS_CATBOOST:
        model_m3 = CatBoostRegressor(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
            random_seed=42 + fold, verbose=0
        )
        model_m3.fit(X_tr_f, z_tr_f)
        c_m3 = optimal_rmspe_multiplier(y_tr_f, np.expm1(model_m3.predict(X_tr_f)))
        oof_m3[va_idx] = c_m3 * np.expm1(model_m3.predict(X_va_f))
        preds_m3 += (c_m3 * np.expm1(model_m3.predict(X_te_f))) / N_SPLITS
    else:
        hgb = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.03, max_leaf_nodes=31,
            l2_regularization=2.0, random_state=42 + fold
        )
        et = ExtraTreesRegressor(
            n_estimators=400, max_depth=18, min_samples_leaf=2,
            random_state=42 + fold, n_jobs=-1
        )
        hgb.fit(X_tr_f, z_tr_f)
        et.fit(X_tr_f, z_tr_f)
        p_tr_blend = 0.6 * np.expm1(hgb.predict(X_tr_f)) + 0.4 * np.expm1(et.predict(X_tr_f))
        c_m3 = optimal_rmspe_multiplier(y_tr_f, p_tr_blend)
        p_va_blend = 0.6 * np.expm1(hgb.predict(X_va_f)) + 0.4 * np.expm1(et.predict(X_va_f))
        p_te_blend = 0.6 * np.expm1(hgb.predict(X_te_f)) + 0.4 * np.expm1(et.predict(X_te_f))
        oof_m3[va_idx] = c_m3 * p_va_blend
        preds_m3 += (c_m3 * p_te_blend) / N_SPLITS

# 4. ENSEMBLE + PÓS-PROCESSAMENTO DE EQUIVALÊNCIA CALIBRADO
oof_ens = (oof_lgb + oof_m3 + oof_xgb) / 3.0
preds_ens = (preds_lgb + preds_m3 + preds_xgb) / 3.0

lookup_full_exata = calcular_lookup_equivalencia(X_train[clean_mask], y_train[clean_mask], COLS_PLANTA_EXATA)
lookup_full_base = calcular_lookup_equivalencia(X_train[clean_mask], y_train[clean_mask], COLS_PLANTA_BASE)

test_eq_exata = X_test.set_index(COLS_PLANTA_EXATA).index.map(lookup_full_exata).values
test_eq_base = X_test.set_index(COLS_PLANTA_BASE).index.map(lookup_full_base).values

best_score = 999.0
best_weights = (0.0, 0.0)

for a_ex in np.linspace(0.0, 0.6, 13):
    for a_bs in np.linspace(0.0, 0.4, 9):
        cand = oof_ens.copy()
        mask_bs = ~np.isnan(oof_eq_base)
        mask_ex = ~np.isnan(oof_eq_exata)
        cand[mask_bs] = a_bs * oof_eq_base[mask_bs] + (1 - a_bs) * cand[mask_bs]
        cand[mask_ex] = a_ex * oof_eq_exata[mask_ex] + (1 - a_ex) * cand[mask_ex]
        score = rmspe(y_train[clean_mask], cand[clean_mask])
        if score < best_score:
            best_score = score
            best_weights = (a_ex, a_bs)

a_ex, a_bs = best_weights
oof_final = oof_ens.copy()
oof_final[~np.isnan(oof_eq_base)] = a_bs * oof_eq_base[~np.isnan(oof_eq_base)] + (1 - a_bs) * oof_final[~np.isnan(oof_eq_base)]
oof_final[~np.isnan(oof_eq_exata)] = a_ex * oof_eq_exata[~np.isnan(oof_eq_exata)] + (1 - a_ex) * oof_final[~np.isnan(oof_eq_exata)]

preds_final = preds_ens.copy()
preds_final[~np.isnan(test_eq_base)] = a_bs * test_eq_base[~np.isnan(test_eq_base)] + (1 - a_bs) * preds_final[~np.isnan(test_eq_base)]
preds_final[~np.isnan(test_eq_exata)] = a_ex * test_eq_exata[~np.isnan(test_eq_exata)] + (1 - a_ex) * preds_final[~np.isnan(test_eq_exata)]

m3_nome = "CatBoost" if HAS_CATBOOST else "HGB + ExtraTrees"
print("\n--- RMSPE Out-of-Fold (Base Limpa) ---")
print(f"LightGBM             : {rmspe(y_train[clean_mask], oof_lgb[clean_mask]):.5f}")
print(f"{m3_nome:<20} : {rmspe(y_train[clean_mask], oof_m3[clean_mask]):.5f}")
print(f"XGBoost              : {rmspe(y_train[clean_mask], oof_xgb[clean_mask]):.5f}")
print(f"Ensemble Puro        : {rmspe(y_train[clean_mask], oof_ens[clean_mask]):.5f}")
print(f"Ensemble + Equival.  : {best_score:.5f} (pesos: exata={a_ex:.2f}, base={a_bs:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v1.csv", index=False)
print("\nArquivo 'submissao_imoveis_v1.csv' gerado com sucesso!")