# Se quiser usar CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost não encontrado — usando HistGradientBoosting no lugar.")

warnings.filterwarnings("ignore")

# 1. CARREGAMENTO E MÉTRICA OFICIAL (RMSPE)
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

def rmspe(y_true, y_pred):
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def optimal_rmspe_multiplier(y_true, y_pred):
    """Fator analítico fechado c* que minimiza sum(((y - c*y_hat)/y)^2)."""
    r = y_pred / y_true
    return np.sum(r) / np.sum(r ** 2)

clean_mask = (train["preco"] >= 50_000) & (train["preco"] <= 10_000_000)

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util_corrigida", "area_extra_corrigida", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util_corrigida"
]

# 2. CORREÇÃO DE ÁREAS E FEATURE ENGINEERING
def preparar_dados(df_train, df_test):
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    # Correção de vírgula deslocada em area_util (ex: 1304 -> 130.4, 2735 -> 273.5)
    mask_ap_10x = (
        (df["tipo"] == "Apartamento")
        & (df["area_util"] > 550)
        & ((df["area_util"] / df["quartos"]) > 155)
        & ((df["vagas"] <= 3) | (df["area_util"] > 1000))
    )
    df["flag_area_corrigida"] = mask_ap_10x.astype(int)
    df["area_util_corrigida"] = np.where(
        mask_ap_10x, df["area_util"] / 10.0, df["area_util"].astype(float)
    )

    # Correção de 2 casas decimais esquecidas em area_extra de apartamentos
    mask_extra_100x = (df["tipo"] == "Apartamento") & (df["area_extra"] > 1000)
    df["area_extra_corrigida"] = np.where(
        mask_extra_100x, df["area_extra"] / 100.0, df["area_extra"].astype(float)
    )

    # Parsing de palavras-chave ocultas em 'diferenciais'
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

    # Razões físicas e estruturais
    au = df["area_util_corrigida"]
    ae = df["area_extra_corrigida"]
    df["area_total"] = au + ae
    df["razao_area_extra"] = ae / (df["area_total"] + 1e-5)
    df["area_por_quarto"] = au / (df["quartos"] + 0.5)
    df["area_por_vaga"] = au / (df["vagas"] + 0.5)
    df["razao_suites"] = df["suites"] / (df["quartos"] + 1e-5)
    df["vagas_por_quarto"] = df["vagas"] / (df["quartos"] + 0.5)
    df["log_area_util"] = np.log1p(au)
    df["log_area_total"] = np.log1p(df["area_total"])

    cols_lazer = [
        "churrasqueira", "estacionamento", "piscina", "playground",
        "quadra", "s_festas", "s_jogos", "s_ginastica", "sauna", "vista_mar"
    ]
    df["score_lazer"] = df[cols_lazer].sum(axis=1)
    df["luxo_interacao"] = df["vista_mar"] * df["log_area_util"]

    df["qtd_unidades_planta_exata"] = df.groupby(COLS_PLANTA_EXATA)["Id"].transform("count")
    df["qtd_unidades_planta_base"] = df.groupby(COLS_PLANTA_BASE)["Id"].transform("count")

    bairro_stats = df.groupby("bairro").agg(
        bairro_area_mediana=("area_util_corrigida", "median"),
        bairro_vagas_media=("vagas", "mean"),
        bairro_lazer_medio=("score_lazer", "mean"),
        bairro_freq=("Id", "count")
    ).reset_index()
    df = df.merge(bairro_stats, on="bairro", how="left")
    df["area_relativa_bairro"] = au / (df["bairro_area_mediana"] + 1e-5)

    df = df.drop(columns=["area_util", "area_extra"])

    n_train = len(df_train)
    cat_cols = ["tipo", "bairro", "tipo_vendedor", "diferenciais"]

    # Versão com strings originais para CatBoost nativo
    df_cat = df.drop(columns=["Id"]).copy()
    for c in cat_cols:
        df_cat[c] = df_cat[c].fillna("missing").astype(str)

    # Versão ordinal para LGBM, XGBoost e ExtraTrees
    df_ord = df.drop(columns=["Id"]).copy()
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df_ord[cat_cols] = oe.fit_transform(df_ord[cat_cols])

    return (
        df_ord.iloc[:n_train].copy(),
        df_ord.iloc[n_train:].copy(),
        df_cat.iloc[:n_train].copy(),
        df_cat.iloc[n_train:].copy(),
        cat_cols,
    )

X_tr_ord, X_te_ord, X_tr_cat, X_te_cat, CAT_COLS = preparar_dados(train, test)
y_train = train["preco"].values

# 3. VALIDAÇÃO CRUZADA 10-FOLD COM MULTI-SEED E DIVERSIDADE DE ARQUITETURAS
N_SPLITS = 10
SEEDS = [42, 2026]
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

model_names = [
    "LGBM_Log",
    "LGBM_Weighted",
    "XGB_Log",
    "XGB_Weighted",
    "CatBoost_Log",
    "CatBoost_Weighted",
    "ExtraTrees_Weighted"
]

oof_preds = {m: np.zeros(len(train)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}

oof_eq_exata = np.full(len(train), np.nan)
oof_eq_base = np.full(len(train), np.nan)

preco_m2_raw = train["preco"] / X_tr_ord["area_util_corrigida"]

def calcular_lookup_equivalencia(df_ref, y_ref, cols_chave):
    aux = df_ref[cols_chave].copy()
    aux["inv_y"] = 1.0 / y_ref
    aux["inv_y2"] = 1.0 / (y_ref ** 2)
    grp = aux.groupby(cols_chave)[["inv_y", "inv_y2"]].sum()
    return grp["inv_y"] / grp["inv_y2"]

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr_ord)):
    tr_clean = tr_idx[clean_mask.iloc[tr_idx]]
    y_tr_f = y_train[tr_clean]
    z_tr_f = np.log1p(y_tr_f)
    w_rmspe = np.clip((500_000.0 / y_tr_f) ** 2, 0.01, 25.0)

    X_tr_f = X_tr_ord.iloc[tr_clean].copy()
    X_va_f = X_tr_ord.iloc[va_idx].copy()
    X_te_f = X_te_ord.copy()

    X_tr_cf = X_tr_cat.iloc[tr_clean].copy()
    X_va_cf = X_tr_cat.iloc[va_idx].copy()
    X_te_cf = X_te_cat.copy()

    # Target Encoding Suavizado Out-of-Fold do Preço/m² por Bairro
    global_opt_m2 = np.sum(1.0 / preco_m2_raw.iloc[tr_clean]) / np.sum(1.0 / (preco_m2_raw.iloc[tr_clean] ** 2))
    aux_m2 = pd.DataFrame({
        "bairro": X_tr_f["bairro"],
        "inv_m2": 1.0 / preco_m2_raw.iloc[tr_clean].values,
        "inv_m2_2": 1.0 / (preco_m2_raw.iloc[tr_clean].values ** 2)
    })
    grp_m2 = aux_m2.groupby("bairro").agg(count=("inv_m2", "count"), s1=("inv_m2", "sum"), s2=("inv_m2_2", "sum")).reset_index()
    grp_m2["te_bairro_pm2"] = (grp_m2["count"] * (grp_m2["s1"] / grp_m2["s2"]) + 12 * global_opt_m2) / (grp_m2["count"] + 12)
    mapa_pm2 = dict(zip(grp_m2["bairro"], grp_m2["te_bairro_pm2"]))

    for df_part in [X_tr_f, X_va_f, X_te_f]:
        df_part["te_bairro_pm2"] = df_part["bairro"].map(mapa_pm2).fillna(global_opt_m2)
        df_part["preco_estimado_m2"] = df_part["te_bairro_pm2"] * df_part["area_util_corrigida"]
        df_part["log_preco_estimado_m2"] = np.log1p(df_part["preco_estimado_m2"])

    # Equivalência Out-of-Fold
    lookup_exata = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_EXATA)
    lookup_base = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_BASE)
    oof_eq_exata[va_idx] = X_va_f.set_index(COLS_PLANTA_EXATA).index.map(lookup_exata).values
    oof_eq_base[va_idx] = X_va_f.set_index(COLS_PLANTA_BASE).index.map(lookup_base).values

    for df_part in [X_va_f, X_te_f]:
        eq_bs = df_part.set_index(COLS_PLANTA_BASE).index.map(lookup_base).values
        df_part["preco_eq_planta"] = np.where(~np.isnan(eq_bs), eq_bs, df_part["preco_estimado_m2"])
        df_part["log_preco_eq_planta"] = np.log1p(df_part["preco_eq_planta"])

    aux_tr = X_tr_f[COLS_PLANTA_BASE].copy()
    aux_tr["inv_y"] = 1.0 / y_tr_f
    aux_tr["inv_y2"] = 1.0 / (y_tr_f ** 2)
    s_iy = aux_tr.groupby(COLS_PLANTA_BASE)["inv_y"].transform("sum") - aux_tr["inv_y"]
    s_iy2 = aux_tr.groupby(COLS_PLANTA_BASE)["inv_y2"].transform("sum") - aux_tr["inv_y2"]
    loo_eq = np.where(s_iy2 > 0, s_iy / s_iy2, X_tr_f["preco_estimado_m2"])
    X_tr_f["preco_eq_planta"] = loo_eq
    X_tr_f["log_preco_eq_planta"] = np.log1p(loo_eq)

    # Replica features OOF numéricas no dataframe do CatBoost
    for col_oof in ["te_bairro_pm2", "preco_estimado_m2", "log_preco_estimado_m2", "preco_eq_planta", "log_preco_eq_planta"]:
        X_tr_cf[col_oof] = X_tr_f[col_oof].values
        X_va_cf[col_oof] = X_va_f[col_oof].values
        X_te_cf[col_oof] = X_te_f[col_oof].values

    # Loop multi-seed para estabilizar previsões
    for seed in SEEDS:
        s_scale = 1.0 / len(SEEDS)
        t_scale = 1.0 / (N_SPLITS * len(SEEDS))

        # 1. LightGBM Log
        lgb_log = LGBMRegressor(
            n_estimators=1600, learning_rate=0.02, num_leaves=31, min_child_samples=15,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=seed + fold, verbose=-1
        )
        lgb_log.fit(X_tr_f, z_tr_f)
        oof_preds["LGBM_Log"][va_idx] += np.expm1(lgb_log.predict(X_va_f)) * s_scale
        test_preds["LGBM_Log"] += np.expm1(lgb_log.predict(X_te_f)) * t_scale

        # 2. LightGBM RMSPE Weighted (especialista em imóveis de alto valor/luxo)
        lgb_w = LGBMRegressor(
            n_estimators=1600, learning_rate=0.02, num_leaves=31, min_child_samples=15,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
            random_state=seed + 100 + fold, verbose=-1
        )
        lgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["LGBM_Weighted"][va_idx] += lgb_w.predict(X_va_f) * s_scale
        test_preds["LGBM_Weighted"] += lgb_w.predict(X_te_f) * t_scale

        # 3. XGBoost Log
        xgb_log = XGBRegressor(
            n_estimators=1600, learning_rate=0.02, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=seed + fold, n_jobs=-1
        )
        xgb_log.fit(X_tr_f, z_tr_f)
        oof_preds["XGB_Log"][va_idx] += np.expm1(xgb_log.predict(X_va_f)) * s_scale
        test_preds["XGB_Log"] += np.expm1(xgb_log.predict(X_te_f)) * t_scale

        # 4. XGBoost RMSPE Weighted (líder nas faixas média e alta)
        xgb_w = XGBRegressor(
            n_estimators=1600, learning_rate=0.02, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
            random_state=seed + 100 + fold, n_jobs=-1
        )
        xgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["XGB_Weighted"][va_idx] += xgb_w.predict(X_va_f) * s_scale
        test_preds["XGB_Weighted"] += xgb_w.predict(X_te_f) * t_scale

        # 5 & 6. CatBoost com categóricas nativas
        if HAS_CATBOOST:
            cb_log = CatBoostRegressor(
                iterations=2200, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
                cat_features=CAT_COLS, random_seed=seed + fold, verbose=0
            )
            cb_log.fit(X_tr_cf, z_tr_f)
            oof_preds["CatBoost_Log"][va_idx] += np.expm1(cb_log.predict(X_va_cf)) * s_scale
            test_preds["CatBoost_Log"] += np.expm1(cb_log.predict(X_te_cf)) * t_scale

            cb_w = CatBoostRegressor(
                iterations=2200, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                cat_features=CAT_COLS, random_seed=seed + 100 + fold, verbose=0
            )
            cb_w.fit(X_tr_cf, y_tr_f, sample_weight=w_rmspe)
            oof_preds["CatBoost_Weighted"][va_idx] += cb_w.predict(X_va_cf) * s_scale
            test_preds["CatBoost_Weighted"] += cb_w.predict(X_te_cf) * t_scale
        else:
            hgb_log = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=3.0, random_state=seed + fold)
            hgb_log.fit(X_tr_f, z_tr_f)
            oof_preds["CatBoost_Log"][va_idx] += np.expm1(hgb_log.predict(X_va_f)) * s_scale
            test_preds["CatBoost_Log"] += np.expm1(hgb_log.predict(X_te_f)) * t_scale

            hgb_w = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=5.0, random_state=seed + 100 + fold)
            hgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
            oof_preds["CatBoost_Weighted"][va_idx] += hgb_w.predict(X_va_f) * s_scale
            test_preds["CatBoost_Weighted"] += hgb_w.predict(X_te_f) * t_scale

        # 7. ExtraTrees Ponderado (diversidade de bagging puro)
        et_w = ExtraTreesRegressor(
            n_estimators=400, max_depth=18, min_samples_leaf=2,
            max_features=0.75, random_state=seed + fold, n_jobs=-1
        )
        et_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["ExtraTrees_Weighted"][va_idx] += et_w.predict(X_va_f) * s_scale
        test_preds["ExtraTrees_Weighted"] += et_w.predict(X_te_f) * t_scale

# 4. CALIBRAÇÃO OOF INDIVIDUAL
y_clean = y_train[clean_mask]
oof_cal = {}
test_cal = {}

print("\n--- RMSPE Out-of-Fold Individual (V4 Multi-Seed) ---")
for m in model_names:
    c_oof = optimal_rmspe_multiplier(y_clean, oof_preds[m][clean_mask])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]
    print(f"{m:<22} (c*={c_oof:.4f}): {rmspe(y_clean, oof_cal[m][clean_mask]):.5f}")

OOF_MAT_CLEAN = np.column_stack([oof_cal[m][clean_mask] for m in model_names])
TEST_MAT = np.column_stack([test_cal[m] for m in model_names])

# 5. PASSO A: PESOS GLOBAIS REGULARIZADOS (BASE DA V2)
def loss_global(w):
    w = w / np.sum(w)
    return rmspe(y_clean, OOF_MAT_CLEAN @ w) + 0.001 * np.sum(w ** 2)

init_w = np.ones(len(model_names)) / len(model_names)
res_glob = minimize(loss_global, init_w, method="SLSQP", bounds=[(0, 1)] * len(model_names))
w_global = res_glob.x / np.sum(res_glob.x)

oof_global_clean = OOF_MAT_CLEAN @ w_global
test_global = TEST_MAT @ w_global

print("\nPesos Globais Regularizados:")
for name, weight in zip(model_names, w_global):
    if weight > 0.01:
        print(f"  {name:<22}: {weight:.3f}")

# 6. PASSO B: SOFT-GATING SIGMÓIDE SUAVE PARA LUXO (> 1.15M, INSIGHT DA V3)
# Gate contínuo g in (0, 1): próximo de 0 abaixo de 800k, 0.5 em 1.15M, próximo de 1 acima de 1.6M
def sigmoid_gate(est):
    z = (np.log(np.maximum(est, 50_000.0)) - np.log(1_150_000.0)) / 0.35
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

g_oof = sigmoid_gate(oof_global_clean)
g_test = sigmoid_gate(test_global)

# Otimiza apenas os pesos do regime de luxo com regularização L2 forte ancorada em w_global
def loss_soft_gating(w_lux):
    w_lux = w_lux / np.sum(w_lux)
    pred = (1.0 - g_oof) * oof_global_clean + g_oof * (OOF_MAT_CLEAN @ w_lux)
    # Regularização impede overfitting nos 465 imóveis caros
    reg_anchor = 0.003 * np.sum((w_lux - w_global) ** 2)
    return rmspe(y_clean, pred) + reg_anchor

res_lux = minimize(loss_soft_gating, w_global, method="SLSQP", bounds=[(0, 1)] * len(model_names))
w_lux = res_lux.x / np.sum(res_lux.x)

print("\nPesos Regime Alto Valor / Luxo (> 1.15M):")
for name, weight in zip(model_names, w_lux):
    if weight > 0.01:
        print(f"  {name:<22}: {weight:.3f}")

oof_soft_clean = (1.0 - g_oof) * oof_global_clean + g_oof * (OOF_MAT_CLEAN @ w_lux)
test_soft = (1.0 - g_test) * test_global + g_test * (TEST_MAT @ w_lux)

oof_v4 = np.zeros(len(train))
oof_v4[clean_mask] = oof_soft_clean

# 7. REFINAMENTO FINAL DE EQUIVALÊNCIA DE PLANTA
lookup_full_exata = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_EXATA)
lookup_full_base = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_BASE)

test_eq_exata = X_te_ord.set_index(COLS_PLANTA_EXATA).index.map(lookup_full_exata).values
test_eq_base = X_te_ord.set_index(COLS_PLANTA_BASE).index.map(lookup_full_base).values

best_score = 999.0
best_eq_w = (0.0, 0.0)
for a_ex in np.linspace(0.0, 0.30, 7):
    for a_bs in np.linspace(0.0, 0.20, 5):
        cand = oof_v4.copy()
        m_bs = ~np.isnan(oof_eq_base)
        m_ex = ~np.isnan(oof_eq_exata)
        cand[m_bs] = a_bs * oof_eq_base[m_bs] + (1 - a_bs) * cand[m_bs]
        cand[m_ex] = a_ex * oof_eq_exata[m_ex] + (1 - a_ex) * cand[m_ex]
        sc = rmspe(y_clean, cand[clean_mask])
        if sc < best_score:
            best_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w
preds_final = test_soft.copy()
preds_final[~np.isnan(test_eq_base)] = a_bs * test_eq_base[~np.isnan(test_eq_base)] + (1 - a_bs) * preds_final[~np.isnan(test_eq_base)]
preds_final[~np.isnan(test_eq_exata)] = a_ex * test_eq_exata[~np.isnan(test_eq_exata)] + (1 - a_ex) * preds_final[~np.isnan(test_eq_exata)]

print(f"\nEnsemble Global V4 OOF RMSPE              : {rmspe(y_clean, oof_global_clean):.5f}")
print(f"Ensemble Soft-Gating V4 OOF RMSPE         : {rmspe(y_clean, oof_soft_clean):.5f}")
print(f"V4 Final (+ Equivalência) OOF RMSPE       : {best_score:.5f} (exata={a_ex:.2f}, base={a_bs:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v4.csv", index=False)
print("\nArquivo 'submissao_imoveis_v4.csv' gerado com sucesso!")