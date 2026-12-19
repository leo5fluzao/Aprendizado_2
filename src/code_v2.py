# Se quiser usar CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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

# Remove apenas os 4 erros extremos de cadastro de preço no treino
clean_mask = (train["preco"] >= 50_000) & (train["preco"] <= 10_000_000)

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util_corrigida", "area_extra_corrigida", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util_corrigida"
]

# 2. CORREÇÃO DE ERROS DE DIGITAÇÃO DE ÁREA + FEATURE ENGINEERING
def criar_features(df_train, df_test):
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    # A) Correção de deslocamento decimal em area_util (ex: 1304 -> 130.4, 2735 -> 273.5)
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

    # Correção de 2 casas decimais esquecidas em area_extra de apartamentos (ex: 6022 -> 60.22)
    mask_extra_100x = (df["tipo"] == "Apartamento") & (df["area_extra"] > 1000)
    df["area_extra_corrigida"] = np.where(
        mask_extra_100x, df["area_extra"] / 100.0, df["area_extra"].astype(float)
    )

    # B) Extração de palavras-chave ocultas na coluna 'diferenciais'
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

    # C) Métricas físicas e estruturais (usando áreas corrigidas!)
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

    # D) Score de infraestrutura / lazer
    cols_lazer = [
        "churrasqueira", "estacionamento", "piscina", "playground",
        "quadra", "s_festas", "s_jogos", "s_ginastica", "sauna", "vista_mar"
    ]
    df["score_lazer"] = df[cols_lazer].sum(axis=1)
    df["luxo_interacao"] = df["vista_mar"] * df["log_area_util"]

    # E) Densidade de unidades equivalentes (sinal de edifício)
    df["qtd_unidades_planta_exata"] = df.groupby(COLS_PLANTA_EXATA)["Id"].transform("count")
    df["qtd_unidades_planta_base"] = df.groupby(COLS_PLANTA_BASE)["Id"].transform("count")

    # F) Agregações espaciais por bairro (apenas X)
    bairro_stats = df.groupby("bairro").agg(
        bairro_area_mediana=("area_util_corrigida", "median"),
        bairro_vagas_media=("vagas", "mean"),
        bairro_lazer_medio=("score_lazer", "mean"),
        bairro_freq=("Id", "count")
    ).reset_index()
    df = df.merge(bairro_stats, on="bairro", how="left")
    df["area_relativa_bairro"] = au / (df["bairro_area_mediana"] + 1e-5)

    # Remove áreas brutas com bug para não confundir splits
    df = df.drop(columns=["area_util", "area_extra"])

    cat_cols = ["tipo", "bairro", "tipo_vendedor", "diferenciais"]
    oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df[cat_cols] = oe.fit_transform(df[cat_cols])

    n_train = len(df_train)
    X_tr = df.iloc[:n_train].drop(columns=["Id"]).copy()
    X_te = df.iloc[n_train:].drop(columns=["Id"]).copy()
    return X_tr, X_te

X_train, X_test = criar_features(train, test)
y_train = train["preco"].values

# 3. VALIDAÇÃO CRUZADA 10-FOLD COM TREINO DUPLO (LOG1P + LINEAR PONDERADO RMSPE)
N_SPLITS = 10
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

model_names = [
    "LGB_Log", "XGB_Log", "M3_Log",
    "LGB_RMSPE_Weighted", "XGB_RMSPE_Weighted", "M3_RMSPE_Weighted"
]
oof_preds = {m: np.zeros(len(train)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}

oof_eq_exata = np.full(len(train), np.nan)
oof_eq_base = np.full(len(train), np.nan)

preco_m2_raw = train["preco"] / X_train["area_util_corrigida"]

def calcular_lookup_equivalencia(df_ref, y_ref, cols_chave):
    aux = df_ref[cols_chave].copy()
    aux["inv_y"] = 1.0 / y_ref
    aux["inv_y2"] = 1.0 / (y_ref ** 2)
    grp = aux.groupby(cols_chave)[["inv_y", "inv_y2"]].sum()
    return grp["inv_y"] / grp["inv_y2"]

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_train)):
    tr_clean = tr_idx[clean_mask.iloc[tr_idx]]

    X_tr_f = X_train.iloc[tr_clean].copy()
    y_tr_f = y_train[tr_clean]
    z_tr_f = np.log1p(y_tr_f)

    # Pesos normalizados da RMSPE para treino na escala linear (sem underflow)
    w_rmspe = np.clip((500_000.0 / y_tr_f) ** 2, 0.01, 25.0)

    X_va_f = X_train.iloc[va_idx].copy()
    X_te_f = X_test.copy()

    # A) Target Encoding Suavizado Out-of-Fold do Preço/m² por Bairro (usando estimador ótimo RMSPE)
    global_opt_m2 = np.sum(1.0 / preco_m2_raw.iloc[tr_clean]) / np.sum(1.0 / (preco_m2_raw.iloc[tr_clean] ** 2))
    aux_m2 = pd.DataFrame({
        "bairro": X_tr_f["bairro"],
        "inv_m2": 1.0 / preco_m2_raw.iloc[tr_clean].values,
        "inv_m2_2": 1.0 / (preco_m2_raw.iloc[tr_clean].values ** 2)
    })
    grp_m2 = aux_m2.groupby("bairro").agg(
        count=("inv_m2", "count"),
        s1=("inv_m2", "sum"),
        s2=("inv_m2_2", "sum")
    ).reset_index()
    grp_m2["opt_m2"] = grp_m2["s1"] / grp_m2["s2"]
    grp_m2["te_bairro_pm2"] = (grp_m2["count"] * grp_m2["opt_m2"] + 12 * global_opt_m2) / (grp_m2["count"] + 12)
    mapa_pm2 = dict(zip(grp_m2["bairro"], grp_m2["te_bairro_pm2"]))

    for df_part in [X_tr_f, X_va_f, X_te_f]:
        df_part["te_bairro_pm2"] = df_part["bairro"].map(mapa_pm2).fillna(global_opt_m2)
        df_part["preco_estimado_m2"] = df_part["te_bairro_pm2"] * df_part["area_util_corrigida"]
        df_part["log_preco_estimado_m2"] = np.log1p(df_part["preco_estimado_m2"])

    # B) Lookup de Equivalência Out-of-Fold (apenas no treino do fold, sem vazamento)
    lookup_exata = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_EXATA)
    lookup_base = calcular_lookup_equivalencia(X_tr_f, y_tr_f, COLS_PLANTA_BASE)

    oof_eq_exata[va_idx] = X_va_f.set_index(COLS_PLANTA_EXATA).index.map(lookup_exata).values
    oof_eq_base[va_idx] = X_va_f.set_index(COLS_PLANTA_BASE).index.map(lookup_base).values

    # Consistência total treino/val/teste: usa apenas COLS_PLANTA_BASE na feature interna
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

    # --- FAMÍLIA 1: MODELOS NA ESCALA LOG1P ---
    lgb_log = LGBMRegressor(
        n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
        random_state=42 + fold, verbose=-1
    )
    lgb_log.fit(X_tr_f, z_tr_f)
    oof_preds["LGB_Log"][va_idx] = np.expm1(lgb_log.predict(X_va_f))
    test_preds["LGB_Log"] += np.expm1(lgb_log.predict(X_te_f)) / N_SPLITS

    xgb_log = XGBRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
        random_state=42 + fold, n_jobs=-1
    )
    xgb_log.fit(X_tr_f, z_tr_f)
    oof_preds["XGB_Log"][va_idx] = np.expm1(xgb_log.predict(X_va_f))
    test_preds["XGB_Log"] += np.expm1(xgb_log.predict(X_te_f)) / N_SPLITS

    if HAS_CATBOOST:
        m3_log = CatBoostRegressor(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
            random_seed=42 + fold, verbose=0
        )
        m3_log.fit(X_tr_f, z_tr_f)
        oof_preds["M3_Log"][va_idx] = np.expm1(m3_log.predict(X_va_f))
        test_preds["M3_Log"] += np.expm1(m3_log.predict(X_te_f)) / N_SPLITS
    else:
        hgb_log = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.03, max_leaf_nodes=31,
            l2_regularization=3.0, random_state=42 + fold
        )
        hgb_log.fit(X_tr_f, z_tr_f)
        oof_preds["M3_Log"][va_idx] = np.expm1(hgb_log.predict(X_va_f))
        test_preds["M3_Log"] += np.expm1(hgb_log.predict(X_te_f)) / N_SPLITS

    # --- FAMÍLIA 2: MODELOS NA ESCALA LINEAR COM PESO DIRETO RMSPE (1/y²) ---
    lgb_w = LGBMRegressor(
        n_estimators=1500, learning_rate=0.02, num_leaves=31, min_child_samples=15,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
        random_state=142 + fold, verbose=-1
    )
    lgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
    oof_preds["LGB_RMSPE_Weighted"][va_idx] = lgb_w.predict(X_va_f)
    test_preds["LGB_RMSPE_Weighted"] += lgb_w.predict(X_te_f) / N_SPLITS

    xgb_w = XGBRegressor(
        n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
        random_state=142 + fold, n_jobs=-1
    )
    xgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
    oof_preds["XGB_RMSPE_Weighted"][va_idx] = xgb_w.predict(X_va_f)
    test_preds["XGB_RMSPE_Weighted"] += xgb_w.predict(X_te_f) / N_SPLITS

    if HAS_CATBOOST:
        m3_w = CatBoostRegressor(
            iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
            random_seed=142 + fold, verbose=0
        )
        m3_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["M3_RMSPE_Weighted"][va_idx] = m3_w.predict(X_va_f)
        test_preds["M3_RMSPE_Weighted"] += m3_w.predict(X_te_f) / N_SPLITS
    else:
        hgb_w = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.03, max_leaf_nodes=31,
            l2_regularization=5.0, random_state=142 + fold
        )
        hgb_w.fit(X_tr_f, y_tr_f, sample_weight=w_rmspe)
        oof_preds["M3_RMSPE_Weighted"][va_idx] = hgb_w.predict(X_va_f)
        test_preds["M3_RMSPE_Weighted"] += hgb_w.predict(X_te_f) / N_SPLITS

# 4. CALIBRAÇÃO ESTRITAMENTE OUT-OF-FOLD DE CADA MODELO + OTIMIZAÇÃO DE ENSEMBLE
print("\n--- RMSPE Out-of-Fold Individual (Calibrado OOF) ---")
oof_cal = {}
test_cal = {}

for m in model_names:
    c_oof = optimal_rmspe_multiplier(y_train[clean_mask], oof_preds[m][clean_mask])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]
    print(f"{m:<22} (c*={c_oof:.4f}): {rmspe(y_train[clean_mask], oof_cal[m][clean_mask]):.5f}")

# Otimiza pesos não-negativos do ensemble via SLSQP direto na RMSPE
OOF_MAT = np.column_stack([oof_cal[m][clean_mask] for m in model_names])
TEST_MAT = np.column_stack([test_cal[m] for m in model_names])
y_clean = y_train[clean_mask]

def loss_func(weights):
    w = weights / np.sum(weights)
    pred = OOF_MAT @ w
    return rmspe(y_clean, pred)

init_w = np.ones(len(model_names)) / len(model_names)
bounds = [(0, 1)] * len(model_names)
res = minimize(loss_func, init_w, method="SLSQP", bounds=bounds)
best_w = res.x / np.sum(res.x)

print("\nPesos ótimos do Ensemble:")
for name, weight in zip(model_names, best_w):
    print(f"  {name:<22}: {weight:.3f}")

oof_ens = np.column_stack([oof_cal[m] for m in model_names]) @ best_w
preds_ens = TEST_MAT @ best_w

# 5. REFINAMENTO FINAL DE EQUIVALÊNCIA (OUT-OF-FOLD)
lookup_full_exata = calcular_lookup_equivalencia(X_train[clean_mask], y_train[clean_mask], COLS_PLANTA_EXATA)
lookup_full_base = calcular_lookup_equivalencia(X_train[clean_mask], y_train[clean_mask], COLS_PLANTA_BASE)

test_eq_exata = X_test.set_index(COLS_PLANTA_EXATA).index.map(lookup_full_exata).values
test_eq_base = X_test.set_index(COLS_PLANTA_BASE).index.map(lookup_full_base).values

best_score = 999.0
best_eq_w = (0.0, 0.0)
for a_ex in np.linspace(0.0, 0.4, 9):
    for a_bs in np.linspace(0.0, 0.3, 7):
        cand = oof_ens.copy()
        m_bs = ~np.isnan(oof_eq_base)
        m_ex = ~np.isnan(oof_eq_exata)
        cand[m_bs] = a_bs * oof_eq_base[m_bs] + (1 - a_bs) * cand[m_bs]
        cand[m_ex] = a_ex * oof_eq_exata[m_ex] + (1 - a_ex) * cand[m_ex]
        sc = rmspe(y_clean, cand[clean_mask])
        if sc < best_score:
            best_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w
preds_final = preds_ens.copy()
preds_final[~np.isnan(test_eq_base)] = a_bs * test_eq_base[~np.isnan(test_eq_base)] + (1 - a_bs) * preds_final[~np.isnan(test_eq_base)]
preds_final[~np.isnan(test_eq_exata)] = a_ex * test_eq_exata[~np.isnan(test_eq_exata)] + (1 - a_ex) * preds_final[~np.isnan(test_eq_exata)]

print(f"\nEnsemble SLSQP OOF RMSPE           : {rmspe(y_clean, oof_ens[clean_mask]):.5f}")
print(f"Ensemble + Equivalência OOF RMSPE  : {best_score:.5f} (exata={a_ex:.2f}, base={a_bs:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v2.csv", index=False)
print("\nArquivo 'submissao_imoveis_v2.csv' gerado com sucesso!")