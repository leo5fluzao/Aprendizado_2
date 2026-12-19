# Se quiser usar CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost não encontrado — usando HistGradientBoosting no lugar.")

warnings.filterwarnings("ignore")

# 1. CARREGAMENTO E MÉTRICA OFICIAL
train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

def rmspe(y_true, y_pred):
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def optimal_rmspe_multiplier(y_true, y_pred):
    r = y_pred / y_true
    return np.sum(r) / np.sum(r ** 2)

clean_mask = (train["preco"] >= 50_000) & (train["preco"] <= 10_000_000)

# Definição das 4 faixas de preço
BINS_FAIXA = [0, 350_000, 650_000, 1_300_000, np.inf]
LABELS_FAIXA = [
    "1. Econômico (<350k)",
    "2. Médio (350k-650k)",
    "3. Alto (650k-1.3M)",
    "4. Luxo (>1.3M)"
]

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util_corrigida", "area_extra_corrigida", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util_corrigida"
]

# 2. PRÉ-PROCESSAMENTO E FEATURE ENGINEERING
def preparar_dados(df_train, df_test):
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    # Correção de vírgula deslocada em area_util e area_extra
    mask_ap_10x = (
        (df["tipo"] == "Apartamento")
        & (df["area_util"] > 550)
        & ((df["area_util"] / df["quartos"]) > 155)
        & ((df["vagas"] <= 3) | (df["area_util"] > 1000))
    )
    df["flag_area_corrigida"] = mask_ap_10x.astype(int)
    df["area_util_corrigida"] = np.where(mask_ap_10x, df["area_util"] / 10.0, df["area_util"].astype(float))

    mask_extra_100x = (df["tipo"] == "Apartamento") & (df["area_extra"] > 1000)
    df["area_extra_corrigida"] = np.where(mask_extra_100x, df["area_extra"] / 100.0, df["area_extra"].astype(float))

    # Parsing de diferenciais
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
    df_tr_raw = df.iloc[:n_train].drop(columns=["Id"]).copy()
    df_te_raw = df.iloc[n_train:].drop(columns=["Id"]).copy()

    # Versão ordinal para árvores
    cat_cols = ["tipo", "bairro", "tipo_vendedor", "diferenciais"]
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df_ord = df.drop(columns=["Id"]).copy()
    df_ord[cat_cols] = oe.fit_transform(df_ord[cat_cols])

    return df_tr_raw, df_te_raw, df_ord.iloc[:n_train].copy(), df_ord.iloc[n_train:].copy()

X_tr_raw, X_te_raw, X_tr_ord, X_te_ord = preparar_dados(train, test)
y_train = train["preco"].values

# 3. VALIDAÇÃO CRUZADA 10-FOLD: TESTANDO TODOS OS MODELOS UM POR UM
N_SPLITS = 10
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

model_names = [
    "1_RegProg_Linear",
    "2_RegProg_PoliG2",
    "3_LGBM_Log",
    "4_LGBM_Weighted",
    "5_XGB_Log",
    "6_XGB_Weighted",
    "7_CatBoost_Log",
    "8_CatBoost_Weighted"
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

    # Target Encoding Out-of-Fold do Preço/m² por Bairro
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

    # --- MODELO 1 & 2: REGRESSÃO PROGRESSIVA (ETAPA 1: LINEAR | ETAPA 2: POLINOMIAL GRAU 2) ---
    cat_cols_raw = ["tipo", "bairro", "tipo_vendedor"]
    num_cols_raw = [
        "quartos", "suites", "vagas", "area_util_corrigida", "area_extra_corrigida",
        "log_area_util", "log_area_total", "area_por_quarto", "razao_suites",
        "score_lazer", "luxo_interacao", "area_relativa_bairro"
    ]

    X_tr_raw_f = X_tr_raw.iloc[tr_clean].copy()
    X_va_raw_f = X_tr_raw.iloc[va_idx].copy()
    X_te_raw_f = X_te_raw.copy()

    for col_oof in ["te_bairro_pm2", "log_preco_estimado_m2", "log_preco_eq_planta"]:
        X_tr_raw_f[col_oof] = X_tr_f[col_oof].values
        X_va_raw_f[col_oof] = X_va_f[col_oof].values
        X_te_raw_f[col_oof] = X_te_f[col_oof].values

    num_reg = num_cols_raw + ["te_bairro_pm2", "log_preco_estimado_m2", "log_preco_eq_planta"]

    # Etapa 1: Regressão Linear Regularizada (Ridge)
    prep_lin = ColumnTransformer([
        ("num", StandardScaler(), num_reg),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_raw)
    ])
    reg_lin = Pipeline([("prep", prep_lin), ("model", Ridge(alpha=15.0))])
    reg_lin.fit(X_tr_raw_f, z_tr_f)
    oof_preds["1_RegProg_Linear"][va_idx] = np.expm1(reg_lin.predict(X_va_raw_f))
    test_preds["1_RegProg_Linear"] += np.expm1(reg_lin.predict(X_te_raw_f)) / N_SPLITS

    # Etapa 2: Regressão Polinomial Progressiva (Grau 2 com interações)
    prep_poly = ColumnTransformer([
        ("num", Pipeline([("sc", StandardScaler()), ("poly", PolynomialFeatures(degree=2, include_bias=False))]), num_reg),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_raw)
    ])
    reg_poly = Pipeline([("prep", prep_poly), ("model", Ridge(alpha=250.0))])
    reg_poly.fit(X_tr_raw_f, z_tr_f)
    oof_preds["2_RegProg_PoliG2"][va_idx] = np.clip(np.expm1(reg_poly.predict(X_va_raw_f)), 50_000, 15_000_000)
    test_preds["2_RegProg_PoliG2"] += np.clip(np.expm1(reg_poly.predict(X_te_raw_f)), 50_000, 15_000_000) / N_SPLITS

    # --- MODELOS 3 & 4: LIGHTGBM ---
    lgb_log = LGBMRegressor(
        n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
        random_state=42 + fold, verbose=-1
    )
    lgb_log.fit(X_tr_f, z_tr_f)
    oof_preds["3_LGBM_Log"][va_idx] = np.expm1(lgb_log.predict(X_va_f))
    test_preds["3_LGBM_Log"] += np.expm1(lgb_log.predict(X_te_f)) / N_SPLITS

    lgb_w = LGBMRegressor(
        n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
        random_state=142 + fold, verbose=-1
    )
    lgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
    oof_preds["4_LGBM_Weighted"][va_idx] = lgb_w.predict(X_va_f)
    test_preds["4_LGBM_Weighted"] += lgb_w.predict(X_te_f) / N_SPLITS

    # --- MODELOS 5 & 6: XGBOOST ---
    xgb_log = XGBRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
        random_state=42 + fold, n_jobs=-1
    )
    xgb_log.fit(X_tr_f, z_tr_f)
    oof_preds["5_XGB_Log"][va_idx] = np.expm1(xgb_log.predict(X_va_f))
    test_preds["5_XGB_Log"] += np.expm1(xgb_log.predict(X_te_f)) / N_SPLITS

    xgb_w = XGBRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
        random_state=142 + fold, n_jobs=-1
    )
    xgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
    oof_preds["6_XGB_Weighted"][va_idx] = xgb_w.predict(X_va_f)
    test_preds["6_XGB_Weighted"] += xgb_w.predict(X_te_f) / N_SPLITS

    # --- MODELOS 7 & 8: CATBOOST (OU HISTGRADIENTBOOSTING) ---
    if HAS_CATBOOST:
        cb_log = CatBoostRegressor(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
            random_seed=42 + fold, verbose=0
        )
        cb_log.fit(X_tr_f, z_tr_f)
        oof_preds["7_CatBoost_Log"][va_idx] = np.expm1(cb_log.predict(X_va_f))
        test_preds["7_CatBoost_Log"] += np.expm1(cb_log.predict(X_te_f)) / N_SPLITS

        cb_w = CatBoostRegressor(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
            random_seed=142 + fold, verbose=0
        )
        cb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["8_CatBoost_Weighted"][va_idx] = cb_w.predict(X_va_f)
        test_preds["8_CatBoost_Weighted"] += cb_w.predict(X_te_f) / N_SPLITS
    else:
        hgb_log = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=3.0, random_state=42 + fold)
        hgb_log.fit(X_tr_f, z_tr_f)
        oof_preds["7_CatBoost_Log"][va_idx] = np.expm1(hgb_log.predict(X_va_f))
        test_preds["7_CatBoost_Log"] += np.expm1(hgb_log.predict(X_te_f)) / N_SPLITS

        hgb_w = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=5.0, random_state=142 + fold)
        hgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["8_CatBoost_Weighted"][va_idx] = hgb_w.predict(X_va_f)
        test_preds["8_CatBoost_Weighted"] += hgb_w.predict(X_te_f) / N_SPLITS

# 4. CALIBRAÇÃO OOF E TABELA COMPARATIVA MODELO A MODELO POR FAIXA DE PREÇO
y_clean = y_train[clean_mask]
oof_cal = {}
test_cal = {}

for m in model_names:
    c_oof = optimal_rmspe_multiplier(y_clean, oof_preds[m][clean_mask])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]

faixas_reais = pd.cut(y_clean, bins=BINS_FAIXA, labels=LABELS_FAIXA)

tabela_resultados = []
for f_label in LABELS_FAIXA:
    mask_f = np.asarray(faixas_reais == f_label)
    linha = {"Faixa de Preço": f_label, "N": int(mask_f.sum())}
    best_m = None
    best_v = 999.0
    for m in model_names:
        val = rmspe(y_clean[mask_f], oof_cal[m][clean_mask][mask_f])
        linha[m] = round(val, 5)
        if val < best_v:
            best_v = val
            best_m = m
    linha["Melhor Modelo"] = best_m
    tabela_resultados.append(linha)

linha_global = {"Faixa de Preço": "GLOBAL (Todas as Faixas)", "N": int(len(y_clean))}
for m in model_names:
    linha_global[m] = round(rmspe(y_clean, oof_cal[m][clean_mask]), 5)
linha_global["Melhor Modelo"] = min(model_names, key=lambda m: linha_global[m])
tabela_resultados.append(linha_global)

df_res = pd.DataFrame(tabela_resultados)
print("\n=== TABELA COMPARATIVA DE RMSPE POR FAIXA DE PREÇO (MODELOS INDIVIDUAIS) ===")
print(df_res.to_string(index=False))

# 5. ROTEAMENTO INTELIGENTE POR FAIXA ESTIMADA (SEM VAZAMENTO NO TESTE!)
oof_router_est = (oof_cal["4_LGBM_Weighted"] + oof_cal["6_XGB_Weighted"] + oof_cal["8_CatBoost_Weighted"]) / 3.0
test_router_est = (test_cal["4_LGBM_Weighted"] + test_cal["6_XGB_Weighted"] + test_cal["8_CatBoost_Weighted"]) / 3.0

faixas_oof_est = pd.cut(oof_router_est[clean_mask], bins=BINS_FAIXA, labels=LABELS_FAIXA)
faixas_test_est = pd.cut(test_router_est, bins=BINS_FAIXA, labels=LABELS_FAIXA)

oof_especialista = np.zeros(len(train))
test_especialista = np.zeros(len(test))

OOF_MAT_CLEAN = np.column_stack([oof_cal[m][clean_mask] for m in model_names])
TEST_MAT = np.column_stack([test_cal[m] for m in model_names])

print("\n=== PESOS ÓTIMOS POR FAIXA DE PREÇO ESTIMADA ===")
oof_clean_final = np.zeros(len(y_clean))

for f_label in LABELS_FAIXA:
    m_tr = np.asarray(faixas_oof_est == f_label)
    m_te = np.asarray(faixas_test_est == f_label)

    def loss_faixa(w):
        w = w / np.sum(w)
        return rmspe(y_clean[m_tr], OOF_MAT_CLEAN[m_tr] @ w)

    init_w = np.ones(len(model_names)) / len(model_names)
    res = minimize(loss_faixa, init_w, method="SLSQP", bounds=[(0, 1)] * len(model_names))
    w_opt = res.x / np.sum(res.x)

    oof_clean_final[m_tr] = OOF_MAT_CLEAN[m_tr] @ w_opt
    test_especialista[m_te] = TEST_MAT[m_te] @ w_opt

    ativos = ", ".join([f"{name}:{w:.2f}" for name, w in zip(model_names, w_opt) if w > 0.03])
    print(f"  {f_label:<22} -> RMSPE: {rmspe(y_clean[m_tr], oof_clean_final[m_tr]):.5f} | {ativos}")

oof_especialista[clean_mask] = oof_clean_final

# 6. REFINAMENTO FINAL DE EQUIVALÊNCIA
lookup_full_exata = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_EXATA)
lookup_full_base = calcular_lookup_equivalencia(X_tr_ord[clean_mask], y_clean, COLS_PLANTA_BASE)

test_eq_exata = X_te_ord.set_index(COLS_PLANTA_EXATA).index.map(lookup_full_exata).values
test_eq_base = X_te_ord.set_index(COLS_PLANTA_BASE).index.map(lookup_full_base).values

best_score = 999.0
best_eq_w = (0.0, 0.0)
for a_ex in np.linspace(0.0, 0.35, 8):
    for a_bs in np.linspace(0.0, 0.25, 6):
        cand = oof_especialista.copy()
        m_bs = ~np.isnan(oof_eq_base)
        m_ex = ~np.isnan(oof_eq_exata)
        cand[m_bs] = a_bs * oof_eq_base[m_bs] + (1 - a_bs) * cand[m_bs]
        cand[m_ex] = a_ex * oof_eq_exata[m_ex] + (1 - a_ex) * cand[m_ex]
        sc = rmspe(y_clean, cand[clean_mask])
        if sc < best_score:
            best_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w
preds_final = test_especialista.copy()
preds_final[~np.isnan(test_eq_base)] = a_bs * test_eq_base[~np.isnan(test_eq_base)] + (1 - a_bs) * preds_final[~np.isnan(test_eq_base)]
preds_final[~np.isnan(test_eq_exata)] = a_ex * test_eq_exata[~np.isnan(test_eq_exata)] + (1 - a_ex) * preds_final[~np.isnan(test_eq_exata)]

print(f"\nRoteador por Faixas OOF RMSPE               : {rmspe(y_clean, oof_clean_final):.5f}")
print(f"Roteador por Faixas + Equivalência OOF     : {best_score:.5f} (exata={a_ex:.2f}, base={a_bs:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v3.csv", index=False)
print("\nArquivo 'submissao_imoveis_v3.csv' gerado com sucesso!")