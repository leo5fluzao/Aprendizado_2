# Se precisar instalar o CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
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

# 2. AUDITORIA E LIMPEZA CONSERVADORA
train_aud = train.copy()

# Correções pontuais identificadas na auditoria do treino
train_aud.loc[train_aud["Id"].isin([2749, 4316]), "preco"] /= 10.0
train_aud.loc[train_aud["Id"] == 6383, "vagas"] = 3

# Máscara de limpeza (remove apenas os 4 erros extremos de cadastro de preço)
clean_mask = (train_aud["preco"] >= 50_000) & (train_aud["preco"] <= 10_000_000)

# Holdout complementar nos 20% menores IDs do treino (simula direção treino -> teste)
q20_id = np.quantile(train_aud.loc[clean_mask, "Id"], 0.20)
id_holdout_mask = (train_aud["Id"] <= q20_id) & clean_mask

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util_corrigida", "area_extra_corrigida", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util_corrigida"
]

# 3. PRÉ-PROCESSAMENTO E FEATURE ENGINEERING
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

    # Agrupamento de categorias raras (baseado apenas no treino para evitar vazamento)
    df["tipo"] = df["tipo"].replace({"Loft": "Outro", "Quitinete": "Outro"})
    freq_bairro_tr = df_train["bairro"].value_counts()
    bairros_validos = set(freq_bairro_tr[freq_bairro_tr >= 10].index)
    df["bairro_grp"] = np.where(df["bairro"].isin(bairros_validos), df["bairro"], "Outros")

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
    df["tem_suite"] = (df["suites"] > 0).astype(int)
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
    cat_cols = ["tipo", "bairro", "bairro_grp", "tipo_vendedor", "diferenciais"]

    # Versão com strings originais para CatBoost nativo
    df_cat = df.drop(columns=["Id"]).copy()
    for c in cat_cols:
        df_cat[c] = df_cat[c].fillna("missing").astype(str)

    # Versão ordinal para LGBM e XGBoost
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

X_tr_ord, X_te_ord, X_tr_cat, X_te_cat, CAT_COLS = preparar_dados(train_aud, test)
y_train = train_aud["preco"].values

# 4. VALIDAÇÃO CRUZADA 10-FOLD MULTI-SEED
N_SPLITS = 10
SEEDS = [42, 2026]
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

model_names = [
    "LGBM_Log_a15",       # Novo: log1p + weight 1/y^1.5
    "XGB_Log_a15",        # Novo: log1p + weight 1/y^1.5
    "CatBoost_Log_a15",   # Novo: log1p + weight 1/y^1.5 (categóricas nativas)
    "XGB_Lin_W2",         # Campeão V4: escala linear + weight 1/y^2
    "CatBoost_Lin_W2",    # Campeão V4: escala linear + weight 1/y^2
]

oof_preds = {m: np.zeros(len(train_aud)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}

# Especialista dedicado para imóveis baratos (<= 355k focus, log1p + 1/y^2)
oof_esp_barato = np.zeros(len(train_aud))
test_esp_barato = np.zeros(len(test))

oof_eq_exata = np.full(len(train_aud), np.nan)
oof_eq_base = np.full(len(train_aud), np.nan)

preco_m2_raw = train_aud["preco"] / X_tr_ord["area_util_corrigida"]

def calcular_lookup_equivalencia(df_ref, y_ref, cols_chave):
    aux = df_ref[cols_chave].copy()
    aux["inv_y"] = 1.0 / y_ref
    aux["inv_y2"] = 1.0 / (y_ref ** 2)
    grp = aux.groupby(cols_chave)[["inv_y", "inv_y2"]].sum()
    return grp["inv_y"] / grp["inv_y2"]

def normalizar_pesos(w):
    return w / np.mean(w)

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr_ord)):
    tr_clean = tr_idx[clean_mask.iloc[tr_idx]]
    y_tr_f = y_train[tr_clean]
    z_tr_f = np.log1p(y_tr_f)

    # Pesos alinhados à RMSPE
    w_a15 = normalizar_pesos(1.0 / (y_tr_f ** 1.5))
    w_a20_log = normalizar_pesos(1.0 / (y_tr_f ** 2.0))
    w_lin_v4 = np.clip((500_000.0 / y_tr_f) ** 2, 0.01, 25.0)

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

    # Replica features OOF no dataframe do CatBoost
    for col_oof in ["te_bairro_pm2", "preco_estimado_m2", "log_preco_estimado_m2", "preco_eq_planta", "log_preco_eq_planta"]:
        X_tr_cf[col_oof] = X_tr_f[col_oof].values
        X_va_cf[col_oof] = X_va_f[col_oof].values
        X_te_cf[col_oof] = X_te_f[col_oof].values

    for seed in SEEDS:
        s_scale = 1.0 / len(SEEDS)
        t_scale = 1.0 / (N_SPLITS * len(SEEDS))

        # 1. LightGBM log1p + weight 1/y^1.5
        lgb_a15 = LGBMRegressor(
            n_estimators=900, learning_rate=0.03, num_leaves=31, min_child_samples=15,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=seed + fold, verbose=-1
        )
        lgb_a15.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
        oof_preds["LGBM_Log_a15"][va_idx] += np.expm1(lgb_a15.predict(X_va_f)) * s_scale
        test_preds["LGBM_Log_a15"] += np.expm1(lgb_a15.predict(X_te_f)) * t_scale

        # 2. XGBoost log1p + weight 1/y^1.5
        xgb_a15 = XGBRegressor(
            n_estimators=1000, learning_rate=0.025, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=seed + fold, n_jobs=-1
        )
        xgb_a15.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
        oof_preds["XGB_Log_a15"][va_idx] += np.expm1(xgb_a15.predict(X_va_f)) * s_scale
        test_preds["XGB_Log_a15"] += np.expm1(xgb_a15.predict(X_te_f)) * t_scale

        # 3. XGBoost escala linear + weight 1/y^2 (campeão V4)
        xgb_lw = XGBRegressor(
            n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
            random_state=seed + 100 + fold, n_jobs=-1
        )
        xgb_lw.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
        oof_preds["XGB_Lin_W2"][va_idx] += xgb_lw.predict(X_va_f) * s_scale
        test_preds["XGB_Lin_W2"] += xgb_lw.predict(X_te_f) * t_scale

        if HAS_CATBOOST:
            # 4. CatBoost log1p + weight 1/y^1.5
            cb_a15 = CatBoostRegressor(
                iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
                cat_features=CAT_COLS, random_seed=seed + fold, verbose=0
            )
            cb_a15.fit(X_tr_cf, z_tr_f, sample_weight=w_a15)
            oof_preds["CatBoost_Log_a15"][va_idx] += np.expm1(cb_a15.predict(X_va_cf)) * s_scale
            test_preds["CatBoost_Log_a15"] += np.expm1(cb_a15.predict(X_te_cf)) * t_scale

            # 5. CatBoost escala linear + weight 1/y^2 (campeão V4)
            cb_lw = CatBoostRegressor(
                iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                cat_features=CAT_COLS, random_seed=seed + 100 + fold, verbose=0
            )
            cb_lw.fit(X_tr_cf, y_tr_f, sample_weight=w_lin_v4)
            oof_preds["CatBoost_Lin_W2"][va_idx] += cb_lw.predict(X_va_cf) * s_scale
            test_preds["CatBoost_Lin_W2"] += cb_lw.predict(X_te_cf) * t_scale

            # 6. Especialista CatBoost para Imóveis Baratos (log1p + 1/y^2 + Bayesian bootstrap)
            cb_esp = CatBoostRegressor(
                iterations=600, learning_rate=0.04, depth=7, random_strength=0,
                bootstrap_type="Bayesian", l2_leaf_reg=5.0,
                cat_features=CAT_COLS, random_seed=seed + 200 + fold, verbose=0
            )
            cb_esp.fit(X_tr_cf, z_tr_f, sample_weight=w_a20_log)
            oof_esp_barato[va_idx] += np.expm1(cb_esp.predict(X_va_cf)) * s_scale
            test_esp_barato += np.expm1(cb_esp.predict(X_te_cf)) * t_scale
        else:
            hgb_a15 = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.03, l2_regularization=3.0, random_state=seed + fold)
            hgb_a15.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
            oof_preds["CatBoost_Log_a15"][va_idx] += np.expm1(hgb_a15.predict(X_va_f)) * s_scale
            test_preds["CatBoost_Log_a15"] += np.expm1(hgb_a15.predict(X_te_f)) * t_scale

            hgb_lw = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=5.0, random_state=seed + 100 + fold)
            hgb_lw.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
            oof_preds["CatBoost_Lin_W2"][va_idx] += hgb_lw.predict(X_va_f) * s_scale
            test_preds["CatBoost_Lin_W2"] += hgb_lw.predict(X_te_f) * t_scale

            hgb_esp = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04, max_depth=7, l2_regularization=5.0, random_state=seed + 200 + fold)
            hgb_esp.fit(X_tr_f, z_tr_f, sample_weight=w_a20_log)
            oof_esp_barato[va_idx] += np.expm1(hgb_esp.predict(X_va_f)) * s_scale
            test_esp_barato += np.expm1(hgb_esp.predict(X_te_f)) * t_scale

# 5. CALIBRAÇÃO OOF INDIVIDUAL E AVALIAÇÃO DUPLA (10-FOLD + HOLDOUT POR ID)
y_clean = y_train[clean_mask]
oof_cal = {}
test_cal = {}

print("\n--- RMSPE Out-of-Fold Individual (V5) ---")
for m in model_names:
    c_oof = optimal_rmspe_multiplier(y_clean, oof_preds[m][clean_mask])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]
    print(f"{m:<22} (c*={c_oof:.4f}): KFold={rmspe(y_clean, oof_cal[m][clean_mask]):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_cal[m][id_holdout_mask]):.5f}")

# Calibra o especialista barato
c_esp = optimal_rmspe_multiplier(y_clean, oof_esp_barato[clean_mask])
oof_esp_cal = c_esp * oof_esp_barato
test_esp_cal = c_esp * test_esp_barato
mask_barato = y_clean <= 355_000
print(f"{'Especialista_Barato':<22} (c*={c_esp:.4f}): KFold={rmspe(y_clean, oof_esp_cal[clean_mask]):.5f} | <=355k={rmspe(y_clean[mask_barato], oof_esp_cal[clean_mask][mask_barato]):.5f}")

# 6. GENERALISTA (OTIMIZAÇÃO SLSQP REGULARIZADA)
OOF_MAT_CLEAN = np.column_stack([oof_cal[m][clean_mask] for m in model_names])
TEST_MAT = np.column_stack([test_cal[m] for m in model_names])

def loss_gen(w):
    w = w / np.sum(w)
    return rmspe(y_clean, OOF_MAT_CLEAN @ w) + 0.001 * np.sum(w ** 2)

init_w = np.ones(len(model_names)) / len(model_names)
res_gen = minimize(loss_gen, init_w, method="SLSQP", bounds=[(0, 1)] * len(model_names))
w_gen = res_gen.x / np.sum(res_gen.x)

print("\nPesos do Generalista V5:")
for name, weight in zip(model_names, w_gen):
    print(f"  {name:<22}: {weight:.3f}")

oof_gen = np.zeros(len(train_aud))
oof_gen[clean_mask] = OOF_MAT_CLEAN @ w_gen
test_gen = TEST_MAT @ w_gen

# 7. PÓS-PROCESSAMENTO POR EQUIVALÊNCIA NO GENERALISTA (SEM VAZAMENTO)
lookup_full_exata = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_EXATA)
lookup_full_base = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_BASE)

test_eq_exata = X_te_ord.set_index(COLS_PLANTA_EXATA).index.map(lookup_full_exata).values
test_eq_base = X_te_ord.set_index(COLS_PLANTA_BASE).index.map(lookup_full_base).values

best_eq_score = 999.0
best_eq_w = (0.0, 0.0)
for a_ex in np.linspace(0.0, 0.35, 8):
    for a_bs in np.linspace(0.0, 0.25, 6):
        cand = oof_gen.copy()
        m_bs = ~np.isnan(oof_eq_base)
        m_ex = ~np.isnan(oof_eq_exata)
        cand[m_bs] = a_bs * oof_eq_base[m_bs] + (1 - a_bs) * cand[m_bs]
        cand[m_ex] = a_ex * oof_eq_exata[m_ex] + (1 - a_ex) * cand[m_ex]
        sc = rmspe(y_clean, cand[clean_mask])
        if sc < best_eq_score:
            best_eq_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w
oof_gen_eq = oof_gen.copy()
oof_gen_eq[~np.isnan(oof_eq_base)] = a_bs * oof_eq_base[~np.isnan(oof_eq_base)] + (1 - a_bs) * oof_gen_eq[~np.isnan(oof_eq_base)]
oof_gen_eq[~np.isnan(oof_eq_exata)] = a_ex * oof_eq_exata[~np.isnan(oof_eq_exata)] + (1 - a_ex) * oof_gen_eq[~np.isnan(oof_eq_exata)]

test_gen_eq = test_gen.copy()
test_gen_eq[~np.isnan(test_eq_base)] = a_bs * test_eq_base[~np.isnan(test_eq_base)] + (1 - a_bs) * test_gen_eq[~np.isnan(test_eq_base)]
test_gen_eq[~np.isnan(test_eq_exata)] = a_ex * test_eq_exata[~np.isnan(test_eq_exata)] + (1 - a_ex) * test_gen_eq[~np.isnan(test_eq_exata)]

# 8. JUIZ CONTÍNUO (ROTEADOR CROSS-FIT ENTRE GENERALISTA E ESPECIALISTA BARATO)
# Pseudo-alvo ótimo: alpha = clip((y - G) / (E - G), 0, 1) com peso ((E - G) / y)^2
diff_oof = oof_esp_cal - oof_gen_eq
safe_mask = (np.abs(diff_oof) > 1e-3) & clean_mask
pseudo_alpha = np.zeros(len(train_aud))
pseudo_alpha[safe_mask] = np.clip((y_train[safe_mask] - oof_gen_eq[safe_mask]) / diff_oof[safe_mask], 0.0, 1.0)
judge_weight = np.zeros(len(train_aud))
judge_weight[safe_mask] = (diff_oof[safe_mask] / y_train[safe_mask]) ** 2

# Features do juiz: sinal físico + previsões dos dois modelos e diferença relativa
def montar_features_juiz(df_base, pred_g, pred_e):
    fj = pd.DataFrame({
        "log_pred_g": np.log1p(np.maximum(pred_g, 1.0)),
        "log_pred_e": np.log1p(np.maximum(pred_e, 1.0)),
        "diff_rel": (pred_e - pred_g) / np.maximum(pred_g, 1.0),
        "area_util": df_base["area_util_corrigida"].values,
        "quartos": df_base["quartos"].values,
        "vagas": df_base["vagas"].values,
        "score_lazer": df_base["score_lazer"].values,
        "bairro_freq": df_base["bairro_freq"].values,
    })
    return fj

X_judge_tr = montar_features_juiz(X_tr_ord, oof_gen_eq, oof_esp_cal)
X_judge_te = montar_features_juiz(X_te_ord, test_gen_eq, test_esp_cal)

oof_alpha_pred = np.zeros(len(train_aud))
test_alpha_pred = np.zeros(len(test))

kf_j = KFold(n_splits=5, shuffle=True, random_state=77)
for j_tr, j_va in kf_j.split(X_judge_tr):
    j_tr_c = j_tr[safe_mask.iloc[j_tr]]
    if HAS_CATBOOST:
        juiz = CatBoostRegressor(
            iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
            random_seed=42, verbose=0
        )
    else:
        juiz = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, max_depth=4, l2_regularization=10.0, random_state=42)
    juiz.fit(X_judge_tr.iloc[j_tr_c], pseudo_alpha[j_tr_c], sample_weight=judge_weight[j_tr_c])
    oof_alpha_pred[j_va] = np.clip(juiz.predict(X_judge_tr.iloc[j_va]), 0.0, 1.0)
    test_alpha_pred += np.clip(juiz.predict(X_judge_te), 0.0, 1.0) / 5.0

# Calibração de escala linear do juiz no OOF para evitar ganho artificial
best_j_score = rmspe(y_clean, oof_gen_eq[clean_mask])
best_j_params = (0.0, 0.0)
for b in np.linspace(-0.4, 0.1, 11):
    for a in np.linspace(0.0, 1.2, 13):
        w_j = np.clip(b + a * oof_alpha_pred[clean_mask], 0.0, 1.0)
        cand = oof_gen_eq[clean_mask] + w_j * (oof_esp_cal[clean_mask] - oof_gen_eq[clean_mask])
        sc = rmspe(y_clean, cand)
        if sc < best_j_score:
            best_j_score = sc
            best_j_params = (b, a)

jb, ja = best_j_params
w_oof_final = np.clip(jb + ja * oof_alpha_pred, 0.0, 1.0)
w_test_final = np.clip(jb + ja * test_alpha_pred, 0.0, 1.0)

oof_final = oof_gen_eq + w_oof_final * (oof_esp_cal - oof_gen_eq)
preds_final = test_gen_eq + w_test_final * (test_esp_cal - test_gen_eq)

print("\n=== RESUMO FINAL V5 ===")
print(f"Generalista Puro          : KFold={rmspe(y_clean, oof_gen[clean_mask]):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_gen[id_holdout_mask]):.5f}")
print(f"Generalista + Equival.    : KFold={rmspe(y_clean, oof_gen_eq[clean_mask]):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_gen_eq[id_holdout_mask]):.5f} (exata={a_ex:.2f}, base={a_bs:.2f})")
print(f"V5 Final (+ Juiz Contínuo): KFold={rmspe(y_clean, oof_final[clean_mask]):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_final[id_holdout_mask]):.5f} (b={jb:.2f}, a={ja:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v5.csv", index=False)
print("\nArquivo 'submissao_imoveis_v5.csv' gerado com sucesso!")