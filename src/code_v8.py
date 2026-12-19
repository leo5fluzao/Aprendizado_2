# Se precisar instalar o CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold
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

# 1. CARREGAMENTO E MÉTRICAS
train_raw = pd.read_csv("conjunto_de_treinamento.csv")
test_raw = pd.read_csv("conjunto_de_teste.csv")

def rmspe(y_true, y_pred):
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def mdape(y_true, y_pred):
    return np.median(np.abs((y_true - y_pred) / y_true))

def bias_rel(y_true, y_pred):
    return np.mean((y_pred / y_true) - 1.0)

def optimal_rmspe_multiplier(y_true, y_pred):
    r = y_pred / y_true
    return np.sum(r) / np.sum(r ** 2)

# 2. AUDITORIA E LIMPEZA VALIDADA
def auditar_e_limpar(df_train, df_test):
    tr = df_train.copy()
    te = df_test.copy()

    tr.loc[tr["Id"].isin([2749, 4316]), "preco"] /= 10.0

    mask_valido = (tr["preco"] >= 50_000) & (tr["preco"] <= 10_000_000)
    tr = tr[mask_valido].copy().reset_index(drop=True)

    pm2 = tr["preco"] / tr["area_util"]
    med_bairro = pm2.groupby(tr["bairro"]).transform("median")
    ratio_pm2 = pm2 / med_bairro

    mask_tr_area = (
        (tr["tipo"] == "Apartamento")
        & ((tr["area_util"] / tr["quartos"]) > 110)
        & (ratio_pm2 < 0.45)
    )
    tr["flag_area_corrigida"] = mask_tr_area.astype(int)
    tr.loc[mask_tr_area, "area_util"] = tr.loc[mask_tr_area, "area_util"] / 10.0

    mask_te_area = (
        (te["tipo"] == "Apartamento")
        & (te["area_util"] > 550)
        & ((te["area_util"] / te["quartos"]) > 155)
        & ((te["vagas"] <= 3) | (te["area_util"] > 1000))
    )
    te["flag_area_corrigida"] = mask_te_area.astype(int)
    te.loc[mask_te_area, "area_util"] = te.loc[mask_te_area, "area_util"] / 10.0

    for df in (tr, te):
        mask_extra = (df["tipo"] == "Apartamento") & (df["area_extra"] > 1000)
        df.loc[mask_extra, "area_extra"] = df.loc[mask_extra, "area_extra"] / 100.0

    tr.loc[tr["Id"] == 6383, "vagas"] = 3
    tr.loc[tr["Id"] == 4327, "vagas"] = 1
    tr.loc[tr["Id"] == 5899, "vagas"] = 3
    te.loc[te["Id"] == 46, "vagas"] = 3

    for df in (tr, te):
        mask_ap_vagas = (df["tipo"] == "Apartamento") & (df["vagas"] > 8)
        df.loc[mask_ap_vagas, "vagas"] = 8

    print(
        f"Limpeza concluída | Treino: {len(tr)} linhas "
        f"(area_util corrigidas: {mask_tr_area.sum()}) | "
        f"Teste: {len(te)} linhas (area_util corrigidas: {mask_te_area.sum()})"
    )
    return tr, te

train, test = auditar_e_limpar(train_raw, test_raw)

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util", "area_extra", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util"
]

# 3. FEATURE ENGINEERING + TF-IDF / SVD EM 'diferenciais'
def preparar_features(df_train, df_test):
    n_train = len(df_train)
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    df["tipo"] = df["tipo"].replace({"Loft": "Outro", "Quitinete": "Outro"})
    freq_bairro_tr = df_train["bairro"].value_counts()
    bairros_validos = set(freq_bairro_tr[freq_bairro_tr >= 10].index)
    df["bairro_grp"] = np.where(df["bairro"].isin(bairros_validos), df["bairro"], "Outros")

    diff_raw = df["diferenciais"].fillna("nenhum").astype(str)
    diff_lower = diff_raw.str.lower()
    extras_texto = [
        "copa", "esquina", "hidromassagem", "children care",
        "quadra de squash", "vestiario", "frente para o mar", "campo de futebol"
    ]
    for termo in extras_texto:
        df["txt_" + termo.replace(" ", "_")] = diff_lower.str.contains(termo, regex=False).astype(int)

    df["qtd_diferenciais_txt"] = np.where(
        diff_lower == "nenhum", 0, diff_lower.str.count(" e ") + diff_lower.str.count(",") + 1
    )

    tfidf = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=2)
    X_tfidf_tr = tfidf.fit_transform(diff_lower.iloc[:n_train])
    X_tfidf_te = tfidf.transform(diff_lower.iloc[n_train:])

    svd = TruncatedSVD(n_components=8, random_state=42)
    svd_all = np.vstack([svd.fit_transform(X_tfidf_tr), svd.transform(X_tfidf_te)])
    for i in range(svd_all.shape[1]):
        df[f"diff_svd_{i}"] = svd_all[:, i]

    au = df["area_util"].astype(float)
    ae = df["area_extra"].astype(float)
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
        bairro_area_mediana=("area_util", "median"),
        bairro_vagas_media=("vagas", "mean"),
        bairro_lazer_medio=("score_lazer", "mean"),
        bairro_freq=("Id", "count")
    ).reset_index()
    df = df.merge(bairro_stats, on="bairro", how="left")
    df["area_relativa_bairro"] = au / (df["bairro_area_mediana"] + 1e-5)

    cat_cols = ["tipo", "bairro", "bairro_grp", "tipo_vendedor", "diferenciais"]

    df_cat = df.drop(columns=["Id"]).copy()
    for c in cat_cols:
        df_cat[c] = df_cat[c].fillna("missing").astype(str)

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

X_tr_ord, X_te_ord, X_tr_cat, X_te_cat, CAT_COLS = preparar_features(train, test)
y_train = train["preco"].values
area_train = train["area_util"].values.astype(float)
area_test = test["area_util"].values.astype(float)
preco_m2_raw = y_train / area_train

# 4. LOOKUP DE EQUIVALÊNCIA COM CONSISTÊNCIA + TARGET ENCODING OOF
def calcular_lookup_equivalencia_com_cv(df_ref, y_ref, cols_chave):
    aux = df_ref[cols_chave].copy()
    aux["y"] = y_ref
    aux["inv_y"] = 1.0 / y_ref
    aux["inv_y2"] = 1.0 / (y_ref ** 2)
    grp = aux.groupby(cols_chave).agg(
        count=("y", "count"),
        s1=("inv_y", "sum"),
        s2=("inv_y2", "sum"),
        std_y=("y", "std"),
        mean_y=("y", "mean"),
    )
    preco_opt = grp["s1"] / grp["s2"]
    cv_grp = (grp["std_y"] / grp["mean_y"]).fillna(0.0)
    consistencia = 1.0 / (1.0 + (cv_grp / 0.25) ** 2)
    return preco_opt, consistencia

def target_encode_pm2_oof(col_tr, col_va, col_te, pm2_tr, global_opt, m=12):
    aux = pd.DataFrame({
        "k": col_tr.values,
        "inv_m2": 1.0 / pm2_tr,
        "inv_m2_2": 1.0 / (pm2_tr ** 2)
    })
    grp = aux.groupby("k").agg(
        count=("inv_m2", "count"),
        s1=("inv_m2", "sum"),
        s2=("inv_m2_2", "sum")
    )
    te_vals = (grp["count"] * (grp["s1"] / grp["s2"]) + m * global_opt) / (grp["count"] + m)
    return (
        col_tr.map(te_vals).fillna(global_opt).values,
        col_va.map(te_vals).fillna(global_opt).values,
        col_te.map(te_vals).fillna(global_opt).values,
    )

def normalizar_pesos(w):
    return w / np.mean(w)

# 5. VALIDAÇÃO CRUZADA: RepeatedStratifiedKFold (5x2 = 10 folds)
N_SPLITS = 5
N_REPEATS = 2
TOTAL_FOLDS = N_SPLITS * N_REPEATS

strata = pd.qcut(np.log1p(y_train), q=10, labels=False)
rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)

model_names = [
    "CatBoost_Log_a15",   # log1p(preco) + 1/y^1.5
    "CatBoost_PM2_a15",   # log1p(preco/m²) + 1/y^1.5
    "CatBoost_Lin_W2",    # escala linear + 1/y^2
    "XGB_Log_a15",        # log1p(preco) + 1/y^1.5
    "XGB_PM2_a15",        # log1p(preco/m²) + 1/y^1.5
    "XGB_Lin_W2",         # escala linear + 1/y^2
    "XGB_Huber_PM2",      # Pseudo-Huber estável em log1p(preco/m²)
    "LGBM_PM2_a15",       # log1p(preco/m²) + 1/y^1.5
]

oof_preds = {m: np.zeros(len(train)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}
fold_scores = {m: [] for m in model_names}

oof_eq_exata = np.zeros(len(train))
oof_eq_exata_cnt = np.zeros(len(train))
oof_eq_exata_conf = np.zeros(len(train))
oof_eq_base = np.zeros(len(train))
oof_eq_base_cnt = np.zeros(len(train))
oof_eq_base_conf = np.zeros(len(train))

print(f"\nTreinando {len(model_names)} modelos em RepeatedStratifiedKFold ({N_SPLITS}x{N_REPEATS} = {TOTAL_FOLDS} folds)...")

for fold, (tr_idx, va_idx) in enumerate(rskf.split(X_tr_ord, strata)):
    y_tr_f = y_train[tr_idx]
    y_va_f = y_train[va_idx]
    a_tr_f = area_train[tr_idx]
    a_va_f = area_train[va_idx]

    z_tr_f = np.log1p(y_tr_f)
    z_pm2_tr_f = np.log1p(y_tr_f / a_tr_f)
    pm2_min = float(np.percentile(z_pm2_tr_f, 0.2))
    pm2_max = float(np.percentile(z_pm2_tr_f, 99.8))

    w_a15 = normalizar_pesos(1.0 / (y_tr_f ** 1.5))
    w_lin_v4 = np.clip((500_000.0 / y_tr_f) ** 2, 0.01, 25.0)

    X_tr_f = X_tr_ord.iloc[tr_idx].copy()
    X_va_f = X_tr_ord.iloc[va_idx].copy()
    X_te_f = X_te_ord.copy()

    X_tr_cf = X_tr_cat.iloc[tr_idx].copy()
    X_va_cf = X_tr_cat.iloc[va_idx].copy()
    X_te_cf = X_te_cat.copy()

    pm2_tr = preco_m2_raw[tr_idx]
    global_opt_m2 = np.sum(1.0 / pm2_tr) / np.sum(1.0 / (pm2_tr ** 2))

    b_tr, b_va, b_te = target_encode_pm2_oof(
        X_tr_f["bairro"], X_va_f["bairro"], X_te_f["bairro"], pm2_tr, global_opt_m2, m=12
    )
    d_tr, d_va, d_te = target_encode_pm2_oof(
        X_tr_f["diferenciais"], X_va_f["diferenciais"], X_te_f["diferenciais"], pm2_tr, global_opt_m2, m=15
    )

    for df_part, bv, dv in [(X_tr_f, b_tr, d_tr), (X_va_f, b_va, d_va), (X_te_f, b_te, d_te)]:
        df_part["te_bairro_pm2"] = bv
        df_part["te_diff_pm2"] = dv
        df_part["preco_estimado_m2"] = df_part["te_bairro_pm2"] * df_part["area_util"]
        df_part["log_preco_estimado_m2"] = np.log1p(df_part["preco_estimado_m2"])

    opt_ex, conf_ex = calcular_lookup_equivalencia_com_cv(X_tr_f, y_tr_f, COLS_PLANTA_EXATA)
    opt_bs, conf_bs = calcular_lookup_equivalencia_com_cv(X_tr_f, y_tr_f, COLS_PLANTA_BASE)

    idx_va_ex = X_va_f.set_index(COLS_PLANTA_EXATA).index
    idx_va_bs = X_va_f.set_index(COLS_PLANTA_BASE).index
    val_ex = idx_va_ex.map(opt_ex).values
    val_ex_c = idx_va_ex.map(conf_ex).fillna(0.0).values
    val_bs = idx_va_bs.map(opt_bs).values
    val_bs_c = idx_va_bs.map(conf_bs).fillna(0.0).values

    m_e = ~np.isnan(val_ex)
    oof_eq_exata[va_idx[m_e]] += val_ex[m_e]
    oof_eq_exata_conf[va_idx[m_e]] += val_ex_c[m_e]
    oof_eq_exata_cnt[va_idx[m_e]] += 1

    m_b = ~np.isnan(val_bs)
    oof_eq_base[va_idx[m_b]] += val_bs[m_b]
    oof_eq_base_conf[va_idx[m_b]] += val_bs_c[m_b]
    oof_eq_base_cnt[va_idx[m_b]] += 1

    for df_part in [X_va_f, X_te_f]:
        eq_bs = df_part.set_index(COLS_PLANTA_BASE).index.map(opt_bs).values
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

    for col_oof in [
        "te_bairro_pm2", "te_diff_pm2", "preco_estimado_m2",
        "log_preco_estimado_m2", "preco_eq_planta", "log_preco_eq_planta"
    ]:
        X_tr_cf[col_oof] = X_tr_f[col_oof].values
        X_va_cf[col_oof] = X_va_f[col_oof].values
        X_te_cf[col_oof] = X_te_f[col_oof].values

    seed = 42 + fold * 13
    preds_va = {}
    preds_te = {}

    # 1. XGBoost log1p(preco)
    xgb_log = XGBRegressor(
        n_estimators=1200, learning_rate=0.022, max_depth=6, min_child_weight=12,
        subsample=0.80, colsample_bytree=0.70, reg_alpha=1.8, reg_lambda=4.0,
        random_state=seed, n_jobs=-1
    )
    xgb_log.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
    preds_va["XGB_Log_a15"] = np.expm1(xgb_log.predict(X_va_f))
    preds_te["XGB_Log_a15"] = np.expm1(xgb_log.predict(X_te_f))

    # 2. XGBoost log1p(preco / area_util)
    xgb_pm2 = XGBRegressor(
        n_estimators=1300, learning_rate=0.022, max_depth=6, min_child_weight=10,
        subsample=0.82, colsample_bytree=0.72, reg_alpha=1.5, reg_lambda=4.5,
        random_state=seed + 1, n_jobs=-1
    )
    xgb_pm2.fit(X_tr_f, z_pm2_tr_f, sample_weight=w_a15)
    preds_va["XGB_PM2_a15"] = np.expm1(xgb_pm2.predict(X_va_f)) * a_va_f
    preds_te["XGB_PM2_a15"] = np.expm1(xgb_pm2.predict(X_te_f)) * area_test

    # 3. XGBoost escala linear + weight 1/y^2
    xgb_lin = XGBRegressor(
        n_estimators=1500, learning_rate=0.020, max_depth=6, min_child_weight=12,
        subsample=0.80, colsample_bytree=0.70, reg_alpha=2.5, reg_lambda=6.0,
        random_state=seed + 2, n_jobs=-1
    )
    xgb_lin.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
    preds_va["XGB_Lin_W2"] = xgb_lin.predict(X_va_f)
    preds_te["XGB_Lin_W2"] = xgb_lin.predict(X_te_f)

    # 4. XGBoost Pseudo-Huber ESTÁVEL (base_score=mediana, huber_slope=1.0, clip antes de expm1)
    xgb_hub = XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=1.0,
        base_score=float(np.median(z_pm2_tr_f)),
        n_estimators=1300, learning_rate=0.025, max_depth=6, min_child_weight=12,
        subsample=0.82, colsample_bytree=0.72, reg_alpha=1.5, reg_lambda=5.0,
        random_state=seed + 3, n_jobs=-1
    )
    xgb_hub.fit(X_tr_f, z_pm2_tr_f, sample_weight=w_a15)
    preds_va["XGB_Huber_PM2"] = np.expm1(np.clip(xgb_hub.predict(X_va_f), pm2_min, pm2_max)) * a_va_f
    preds_te["XGB_Huber_PM2"] = np.expm1(np.clip(xgb_hub.predict(X_te_f), pm2_min, pm2_max)) * area_test

    # 5. LightGBM log1p(preco/m²) + 1/y^1.5 (substitui o LGBM_MAPE que não convergiu)
    lgb_pm2 = LGBMRegressor(
        n_estimators=1200, learning_rate=0.025, num_leaves=31,
        min_child_samples=16, subsample=0.80, colsample_bytree=0.72,
        reg_alpha=1.5, reg_lambda=4.0, random_state=seed + 4, verbose=-1
    )
    lgb_pm2.fit(X_tr_f, z_pm2_tr_f, sample_weight=w_a15)
    preds_va["LGBM_PM2_a15"] = np.expm1(lgb_pm2.predict(X_va_f)) * a_va_f
    preds_te["LGBM_PM2_a15"] = np.expm1(lgb_pm2.predict(X_te_f)) * area_test

    if HAS_CATBOOST:
        cb_log = CatBoostRegressor(
            iterations=2200, learning_rate=0.028, depth=6, l2_leaf_reg=7.0,
            random_strength=1.2, cat_features=CAT_COLS, random_seed=seed + 5, verbose=0
        )
        cb_log.fit(X_tr_cf, z_tr_f, sample_weight=w_a15)
        preds_va["CatBoost_Log_a15"] = np.expm1(cb_log.predict(X_va_cf))
        preds_te["CatBoost_Log_a15"] = np.expm1(cb_log.predict(X_te_cf))

        cb_pm2 = CatBoostRegressor(
            iterations=2400, learning_rate=0.025, depth=7, l2_leaf_reg=6.0,
            random_strength=1.0, cat_features=CAT_COLS, random_seed=seed + 6, verbose=0
        )
        cb_pm2.fit(X_tr_cf, z_pm2_tr_f, sample_weight=w_a15)
        preds_va["CatBoost_PM2_a15"] = np.expm1(cb_pm2.predict(X_va_cf)) * a_va_f
        preds_te["CatBoost_PM2_a15"] = np.expm1(cb_pm2.predict(X_te_cf)) * area_test

        cb_lin = CatBoostRegressor(
            iterations=2200, learning_rate=0.028, depth=6, l2_leaf_reg=9.0,
            random_strength=1.2, cat_features=CAT_COLS, random_seed=seed + 7, verbose=0
        )
        cb_lin.fit(X_tr_cf, y_tr_f, sample_weight=w_lin_v4)
        preds_va["CatBoost_Lin_W2"] = cb_lin.predict(X_va_cf)
        preds_te["CatBoost_Lin_W2"] = cb_lin.predict(X_te_cf)
    else:
        hgb_log = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.03, l2_regularization=4.0, random_state=seed + 5)
        hgb_log.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
        preds_va["CatBoost_Log_a15"] = np.expm1(hgb_log.predict(X_va_f))
        preds_te["CatBoost_Log_a15"] = np.expm1(hgb_log.predict(X_te_f))

        hgb_pm2 = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.03, l2_regularization=4.0, random_state=seed + 6)
        hgb_pm2.fit(X_tr_f, z_pm2_tr_f, sample_weight=w_a15)
        preds_va["CatBoost_PM2_a15"] = np.expm1(hgb_pm2.predict(X_va_f)) * a_va_f
        preds_te["CatBoost_PM2_a15"] = np.expm1(hgb_pm2.predict(X_te_f)) * area_test

        hgb_lin = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.03, l2_regularization=6.0, random_state=seed + 7)
        hgb_lin.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
        preds_va["CatBoost_Lin_W2"] = hgb_lin.predict(X_va_f)
        preds_te["CatBoost_Lin_W2"] = hgb_lin.predict(X_te_f)

    for m in model_names:
        oof_preds[m][va_idx] += preds_va[m] / N_REPEATS
        test_preds[m] += preds_te[m] / TOTAL_FOLDS
        c_f = optimal_rmspe_multiplier(y_va_f, preds_va[m])
        fold_scores[m].append(rmspe(y_va_f, c_f * preds_va[m]))

oof_eq_ex_avg = np.where(oof_eq_exata_cnt > 0, oof_eq_exata / np.maximum(oof_eq_exata_cnt, 1), np.nan)
oof_eq_ex_conf_avg = np.where(oof_eq_exata_cnt > 0, oof_eq_exata_conf / np.maximum(oof_eq_exata_cnt, 1), 0.0)
oof_eq_bs_avg = np.where(oof_eq_base_cnt > 0, oof_eq_base / np.maximum(oof_eq_base_cnt, 1), np.nan)
oof_eq_bs_conf_avg = np.where(oof_eq_base_cnt > 0, oof_eq_base_conf / np.maximum(oof_eq_base_cnt, 1), 0.0)

# 6. CALIBRAÇÃO E FILTRO DE SEGURANÇA (np.isfinite)
oof_cal = {}
test_cal = {}
valid_models = []

print("\n--- Diagnóstico Individual (RepeatedStratifiedKFold 5x2) ---")
for m in model_names:
    if not (np.all(np.isfinite(oof_preds[m])) and np.all(np.isfinite(test_preds[m]))):
        print(f"{m:<20} : IGNORADO (contém NaN/Inf)")
        continue
    c_oof = optimal_rmspe_multiplier(y_train, oof_preds[m])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]
    valid_models.append(m)
    print(
        f"{m:<20} (c*={c_oof:.4f}): "
        f"RMSPE={rmspe(y_train, oof_cal[m]):.5f} "
        f"(fold={np.mean(fold_scores[m]):.5f}±{np.std(fold_scores[m]):.5f}) | "
        f"MdAPE={mdape(y_train, oof_cal[m]):.4f} | "
        f"Viés={bias_rel(y_train, oof_cal[m]):+.4f}"
    )

# 7. BLEND SLSQP REGULARIZADO
OOF_MAT = np.column_stack([oof_cal[m] for m in valid_models])
TEST_MAT = np.column_stack([test_cal[m] for m in valid_models])

def loss_blend(w):
    w = w / np.sum(w)
    return rmspe(y_train, OOF_MAT @ w) + 0.001 * np.sum(w ** 2)

init_w = np.ones(len(valid_models)) / len(valid_models)
res_blend = minimize(loss_blend, init_w, method="SLSQP", bounds=[(0, 1)] * len(valid_models))
w_blend = res_blend.x / np.sum(res_blend.x)

print("\nPesos do Blend V8 Corrigido (SLSQP regularizado):")
for name, weight in zip(valid_models, w_blend):
    print(f"  {name:<20}: {weight:.3f}")

oof_blend = OOF_MAT @ w_blend
test_blend = TEST_MAT @ w_blend

# 8. EQUIVALÊNCIA PONDERADA PELA CONSISTÊNCIA DO GRUPO
opt_full_ex, conf_full_ex = calcular_lookup_equivalencia_com_cv(X_tr_ord, y_train, COLS_PLANTA_EXATA)
opt_full_bs, conf_full_bs = calcular_lookup_equivalencia_com_cv(X_tr_ord, y_train, COLS_PLANTA_BASE)

idx_te_ex = X_te_ord.set_index(COLS_PLANTA_EXATA).index
idx_te_bs = X_te_ord.set_index(COLS_PLANTA_BASE).index
test_eq_exata = idx_te_ex.map(opt_full_ex).values
test_eq_exata_conf = idx_te_ex.map(conf_full_ex).fillna(0.0).values
test_eq_base = idx_te_bs.map(opt_full_bs).values
test_eq_base_conf = idx_te_bs.map(conf_full_bs).fillna(0.0).values

best_eq_score = 999.0
best_eq_w = (0.0, 0.0)
for a_ex in np.linspace(0.0, 0.45, 10):
    for a_bs in np.linspace(0.0, 0.30, 7):
        cand = oof_blend.copy()
        m_bs = ~np.isnan(oof_eq_bs_avg)
        m_ex = ~np.isnan(oof_eq_ex_avg)
        w_bs = a_bs * oof_eq_bs_conf_avg[m_bs]
        w_ex = a_ex * oof_eq_ex_conf_avg[m_ex]
        cand[m_bs] = w_bs * oof_eq_bs_avg[m_bs] + (1.0 - w_bs) * cand[m_bs]
        cand[m_ex] = w_ex * oof_eq_ex_avg[m_ex] + (1.0 - w_ex) * cand[m_ex]
        sc = rmspe(y_train, cand)
        if sc < best_eq_score:
            best_eq_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w

oof_final = oof_blend.copy()
m_bs_o = ~np.isnan(oof_eq_bs_avg)
m_ex_o = ~np.isnan(oof_eq_ex_avg)
oof_final[m_bs_o] = (a_bs * oof_eq_bs_conf_avg[m_bs_o]) * oof_eq_bs_avg[m_bs_o] + (1.0 - a_bs * oof_eq_bs_conf_avg[m_bs_o]) * oof_final[m_bs_o]
oof_final[m_ex_o] = (a_ex * oof_eq_ex_conf_avg[m_ex_o]) * oof_eq_ex_avg[m_ex_o] + (1.0 - a_ex * oof_eq_ex_conf_avg[m_ex_o]) * oof_final[m_ex_o]

preds_final = test_blend.copy()
m_bs_t = ~np.isnan(test_eq_base)
m_ex_t = ~np.isnan(test_eq_exata)
preds_final[m_bs_t] = (a_bs * test_eq_base_conf[m_bs_t]) * test_eq_base[m_bs_t] + (1.0 - a_bs * test_eq_base_conf[m_bs_t]) * preds_final[m_bs_t]
preds_final[m_ex_t] = (a_ex * test_eq_exata_conf[m_ex_t]) * test_eq_exata[m_ex_t] + (1.0 - a_ex * test_eq_exata_conf[m_ex_t]) * preds_final[m_ex_t]

print("\n=== RESUMO FINAL V8 CORRIGIDO ===")
print(f"Blend V8 Puro ({len(valid_models)} modelos)         : RMSPE={rmspe(y_train, oof_blend):.5f} | MdAPE={mdape(y_train, oof_blend):.4f} | Viés={bias_rel(y_train, oof_blend):+.4f}")
print(f"V8 Final (+ Equival. Consistência) : RMSPE={rmspe(y_train, oof_final):.5f} | MdAPE={mdape(y_train, oof_final):.4f} | Viés={bias_rel(y_train, oof_final):+.4f} (exata={a_ex:.2f}, base={a_bs:.2f})")

q_bins = pd.qcut(y_train, q=4, labels=[0, 1, 2, 3])
q_str = " | ".join([f"Q{q+1}: {rmspe(y_train[q_bins==q], oof_final[q_bins==q]):.4f}" for q in range(4)])
print(f"RMSPE por Quartil (V8 Final)       : {q_str}")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v8.csv", index=False)
print("\nArquivo 'submissao_imoveis_v8.csv' gerado com sucesso!")