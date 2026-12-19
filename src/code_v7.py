# Se precisar instalar o CatBoost no Colab, descomente a linha abaixo:
# !pip install -q catboost

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    print("CatBoost não encontrado — usando HistGradientBoosting no lugar.")

warnings.filterwarnings("ignore")

# 1. CARREGAMENTO E MÉTRICA OFICIAL (RMSPE)
train_raw = pd.read_csv("conjunto_de_treinamento.csv")
test_raw = pd.read_csv("conjunto_de_teste.csv")

def rmspe(y_true, y_pred):
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def optimal_rmspe_multiplier(y_true, y_pred):
    """Fator analítico fechado c* que minimiza sum(((y - c*y_hat)/y)^2)."""
    r = y_pred / y_true
    return np.sum(r) / np.sum(r ** 2)

# 2. AUDITORIA E LIMPEZA VALIDADA (MESMA BASE DA V6-2)
def auditar_e_limpar(df_train, df_test):
    tr = df_train.copy()
    te = df_test.copy()

    # Preços com zero extra (erro de 10x apenas no treino)
    tr.loc[tr["Id"].isin([2749, 4316]), "preco"] /= 10.0

    # Exclusão apenas dos 4 preços irrecuperáveis
    mask_valido = (tr["preco"] >= 50_000) & (tr["preco"] <= 10_000_000)
    tr = tr[mask_valido].copy().reset_index(drop=True)

    # Correção de vírgula deslocada em area_util (treino: 21 casos, inclui Id 3586)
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

    # Teste (sem preco): regra determinística conservadora (corrige 2735, 577, 569)
    mask_te_area = (
        (te["tipo"] == "Apartamento")
        & (te["area_util"] > 550)
        & ((te["area_util"] / te["quartos"]) > 155)
        & ((te["vagas"] <= 3) | (te["area_util"] > 1000))
    )
    te["flag_area_corrigida"] = mask_te_area.astype(int)
    te.loc[mask_te_area, "area_util"] = te.loc[mask_te_area, "area_util"] / 10.0

    # Correção de area_extra de apartamentos (> 1000 -> / 100)
    for df in (tr, te):
        mask_extra = (df["tipo"] == "Apartamento") & (df["area_extra"] > 1000)
        df.loc[mask_extra, "area_extra"] = df.loc[mask_extra, "area_extra"] / 100.0

    # Vagas extremas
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

# Holdout complementar nos 20% menores IDs do treino
q20_id = np.quantile(train["Id"], 0.20)
id_holdout_mask = (train["Id"] <= q20_id).values

COLS_PLANTA_EXATA = [
    "tipo", "bairro", "quartos", "suites", "vagas",
    "area_util", "area_extra", "diferenciais"
]
COLS_PLANTA_BASE = [
    "tipo", "bairro", "quartos", "suites", "vagas", "area_util"
]
KNN_COLS = ["area_util", "quartos", "suites", "vagas", "vista_mar"]

# 3. FEATURE ENGINEERING
def preparar_features(df_train, df_test):
    df = pd.concat([df_train.drop(columns=["preco"]), df_test], ignore_index=True)

    df["tipo"] = df["tipo"].replace({"Loft": "Outro", "Quitinete": "Outro"})
    freq_bairro_tr = df_train["bairro"].value_counts()
    bairros_validos = set(freq_bairro_tr[freq_bairro_tr >= 10].index)
    df["bairro_grp"] = np.where(df["bairro"].isin(bairros_validos), df["bairro"], "Outros")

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

    n_train = len(df_train)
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

# 4. FUNÇÕES AUXILIARES: EQUIVALÊNCIA COM CONSISTÊNCIA E KNN INTRA-BAIRRO
def calcular_lookup_equivalencia_com_cv(df_ref, y_ref, cols_chave):
    """Retorna (preco_otimo_rmspe, fator_consistencia) por grupo de planta."""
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
    # Coeficiente de variação interno (0 se count == 1)
    cv_grp = (grp["std_y"] / grp["mean_y"]).fillna(0.0)
    # Consistência entre 0 e 1: grupos com preço muito conflitante perdem peso
    consistencia = 1.0 / (1.0 + (cv_grp / 0.25) ** 2)
    return preco_opt, consistencia

def prever_knn_intrabairro(df_ref, y_ref, df_val, k=7):
    """Estimador ótimo da RMSPE ponderado pelos k vizinhos no mesmo bairro."""
    pm2_ref = y_ref / df_ref["area_util"].values
    global_opt = np.sum(1.0 / pm2_ref) / np.sum(1.0 / (pm2_ref ** 2))
    out_pm2 = np.full(len(df_val), global_opt)

    sc = StandardScaler()
    X_r_all = sc.fit_transform(df_ref[KNN_COLS].fillna(0).values)
    X_v_all = sc.transform(df_val[KNN_COLS].fillna(0).values)

    for b in df_val["bairro"].unique():
        m_r = (df_ref["bairro"] == b).values
        m_v = (df_val["bairro"] == b).values
        n_r = m_r.sum()
        if n_r < 3:
            continue
        k_use = min(k, n_r)
        nn = NearestNeighbors(n_neighbors=k_use).fit(X_r_all[m_r])
        dists, idxs = nn.kneighbors(X_v_all[m_v])
        w = 1.0 / (dists + 0.15)
        pm2_b = pm2_ref[m_r][idxs]
        out_pm2[m_v] = np.sum(w / pm2_b, axis=1) / np.sum(w / (pm2_b ** 2), axis=1)

    return out_pm2 * df_val["area_util"].values

# 5. VALIDAÇÃO CRUZADA 10-FOLD MULTI-SEED
N_SPLITS = 10
SEEDS = [42, 2026]
kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

model_names = [
    "XGB_Log_a15",
    "CatBoost_Log_a15",
    "XGB_Lin_W2",
    "CatBoost_Lin_W2",
    "KNN_IntraBairro",
]

oof_preds = {m: np.zeros(len(train)) for m in model_names}
test_preds = {m: np.zeros(len(test)) for m in model_names}

# Para escolha limpa de k no KNN fora das árvores
oof_knn_k = {k: np.zeros(len(train)) for k in [5, 7, 10, 15]}
test_knn_k = {k: np.zeros(len(test)) for k in [5, 7, 10, 15]}

oof_eq_exata = np.full(len(train), np.nan)
oof_eq_exata_conf = np.zeros(len(train))
oof_eq_base = np.full(len(train), np.nan)
oof_eq_base_conf = np.zeros(len(train))

preco_m2_raw = train["preco"] / train["area_util"]

def normalizar_pesos(w):
    return w / np.mean(w)

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_tr_ord)):
    y_tr_f = y_train[tr_idx]
    z_tr_f = np.log1p(y_tr_f)

    w_a15 = normalizar_pesos(1.0 / (y_tr_f ** 1.5))
    w_lin_v4 = np.clip((500_000.0 / y_tr_f) ** 2, 0.01, 25.0)

    X_tr_f = X_tr_ord.iloc[tr_idx].copy()
    X_va_f = X_tr_ord.iloc[va_idx].copy()
    X_te_f = X_te_ord.copy()

    X_tr_cf = X_tr_cat.iloc[tr_idx].copy()
    X_va_cf = X_tr_cat.iloc[va_idx].copy()
    X_te_cf = X_te_cat.copy()

    # Target Encoding Suavizado Out-of-Fold do Preço/m² por Bairro
    pm2_tr = preco_m2_raw.iloc[tr_idx].values
    global_opt_m2 = np.sum(1.0 / pm2_tr) / np.sum(1.0 / (pm2_tr ** 2))
    aux_m2 = pd.DataFrame({
        "bairro": X_tr_f["bairro"],
        "inv_m2": 1.0 / pm2_tr,
        "inv_m2_2": 1.0 / (pm2_tr ** 2)
    })
    grp_m2 = aux_m2.groupby("bairro").agg(
        count=("inv_m2", "count"),
        s1=("inv_m2", "sum"),
        s2=("inv_m2_2", "sum")
    ).reset_index()
    grp_m2["te_bairro_pm2"] = (
        grp_m2["count"] * (grp_m2["s1"] / grp_m2["s2"]) + 12 * global_opt_m2
    ) / (grp_m2["count"] + 12)
    mapa_pm2 = dict(zip(grp_m2["bairro"], grp_m2["te_bairro_pm2"]))

    for df_part in [X_tr_f, X_va_f, X_te_f]:
        df_part["te_bairro_pm2"] = df_part["bairro"].map(mapa_pm2).fillna(global_opt_m2)
        df_part["preco_estimado_m2"] = df_part["te_bairro_pm2"] * df_part["area_util"]
        df_part["log_preco_estimado_m2"] = np.log1p(df_part["preco_estimado_m2"])

    # Equivalência Out-of-Fold com consistência interna do grupo
    opt_ex, conf_ex = calcular_lookup_equivalencia_com_cv(X_tr_f, y_tr_f, COLS_PLANTA_EXATA)
    opt_bs, conf_bs = calcular_lookup_equivalencia_com_cv(X_tr_f, y_tr_f, COLS_PLANTA_BASE)

    idx_va_ex = X_va_f.set_index(COLS_PLANTA_EXATA).index
    idx_va_bs = X_va_f.set_index(COLS_PLANTA_BASE).index
    oof_eq_exata[va_idx] = idx_va_ex.map(opt_ex).values
    oof_eq_exata_conf[va_idx] = idx_va_ex.map(conf_ex).fillna(0.0).values
    oof_eq_base[va_idx] = idx_va_bs.map(opt_bs).values
    oof_eq_base_conf[va_idx] = idx_va_bs.map(conf_bs).fillna(0.0).values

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

    # Replica features OOF no dataframe do CatBoost
    for col_oof in ["te_bairro_pm2", "preco_estimado_m2", "log_preco_estimado_m2", "preco_eq_planta", "log_preco_eq_planta"]:
        X_tr_cf[col_oof] = X_tr_f[col_oof].values
        X_va_cf[col_oof] = X_va_f[col_oof].values
        X_te_cf[col_oof] = X_te_f[col_oof].values

    # KNN intra-bairro independente (avalia k in [5, 7, 10, 15])
    for k in [5, 7, 10, 15]:
        oof_knn_k[k][va_idx] = prever_knn_intrabairro(train.iloc[tr_idx], y_tr_f, train.iloc[va_idx], k=k)
        test_knn_k[k] += prever_knn_intrabairro(train.iloc[tr_idx], y_tr_f, test, k=k) / N_SPLITS

    # Árvores multi-seed
    for seed in SEEDS:
        s_scale = 1.0 / len(SEEDS)
        t_scale = 1.0 / (N_SPLITS * len(SEEDS))

        # 1. XGBoost log1p + weight 1/y^1.5
        xgb_a15 = XGBRegressor(
            n_estimators=1000, learning_rate=0.025, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=1.5, reg_lambda=3.0,
            random_state=seed + fold, n_jobs=-1
        )
        xgb_a15.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
        oof_preds["XGB_Log_a15"][va_idx] += np.expm1(xgb_a15.predict(X_va_f)) * s_scale
        test_preds["XGB_Log_a15"] += np.expm1(xgb_a15.predict(X_te_f)) * t_scale

        # 2. XGBoost escala linear + weight 1/y^2
        xgb_lw = XGBRegressor(
            n_estimators=1500, learning_rate=0.02, max_depth=6, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=5.0,
            random_state=seed + 100 + fold, n_jobs=-1
        )
        xgb_lw.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
        oof_preds["XGB_Lin_W2"][va_idx] += xgb_lw.predict(X_va_f) * s_scale
        test_preds["XGB_Lin_W2"] += xgb_lw.predict(X_te_f) * t_scale

        if HAS_CATBOOST:
            # 3. CatBoost log1p + weight 1/y^1.5
            cb_a15 = CatBoostRegressor(
                iterations=1800, learning_rate=0.03, depth=6, l2_leaf_reg=6.0,
                cat_features=CAT_COLS, random_seed=seed + fold, verbose=0
            )
            cb_a15.fit(X_tr_cf, z_tr_f, sample_weight=w_a15)
            oof_preds["CatBoost_Log_a15"][va_idx] += np.expm1(cb_a15.predict(X_va_cf)) * s_scale
            test_preds["CatBoost_Log_a15"] += np.expm1(cb_a15.predict(X_te_cf)) * t_scale

            # 4. CatBoost escala linear + weight 1/y^2
            cb_lw = CatBoostRegressor(
                iterations=2000, learning_rate=0.03, depth=6, l2_leaf_reg=8.0,
                cat_features=CAT_COLS, random_seed=seed + 100 + fold, verbose=0
            )
            cb_lw.fit(X_tr_cf, y_tr_f, sample_weight=w_lin_v4)
            oof_preds["CatBoost_Lin_W2"][va_idx] += cb_lw.predict(X_va_cf) * s_scale
            test_preds["CatBoost_Lin_W2"] += cb_lw.predict(X_te_cf) * t_scale
        else:
            hgb_a15 = HistGradientBoostingRegressor(max_iter=700, learning_rate=0.03, l2_regularization=3.0, random_state=seed + fold)
            hgb_a15.fit(X_tr_f, z_tr_f, sample_weight=w_a15)
            oof_preds["CatBoost_Log_a15"][va_idx] += np.expm1(hgb_a15.predict(X_va_f)) * s_scale
            test_preds["CatBoost_Log_a15"] += np.expm1(hgb_a15.predict(X_te_f)) * t_scale

            hgb_lw = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.03, l2_regularization=5.0, random_state=seed + 100 + fold)
            hgb_lw.fit(X_tr_f, y_tr_f, sample_weight=w_lin_v4)
            oof_preds["CatBoost_Lin_W2"][va_idx] += hgb_lw.predict(X_va_f) * s_scale
            test_preds["CatBoost_Lin_W2"] += hgb_lw.predict(X_te_f) * t_scale

# 6. ESCOLHA DO MELHOR k DO KNN NO OOF
print("\n--- Comparação de k no KNN Intra-Bairro (OOF) ---")
best_k = None
best_k_score = 999.0
for k in [5, 7, 10, 15]:
    ck = optimal_rmspe_multiplier(y_train, oof_knn_k[k])
    sc_kf = rmspe(y_train, ck * oof_knn_k[k])
    sc_ho = rmspe(y_train[id_holdout_mask], (ck * oof_knn_k[k])[id_holdout_mask])
    print(f"  k={k:<2} (c*={ck:.4f}): KFold={sc_kf:.5f} | Holdout_ID={sc_ho:.5f}")
    if sc_kf < best_k_score:
        best_k_score = sc_kf
        best_k = k

print(f"-> KNN selecionado: k={best_k}")
oof_preds["KNN_IntraBairro"] = oof_knn_k[best_k]
test_preds["KNN_IntraBairro"] = test_knn_k[best_k]

# 7. CALIBRAÇÃO OOF INDIVIDUAL
oof_cal = {}
test_cal = {}

print("\n--- RMSPE Out-of-Fold Individual (V7) ---")
for m in model_names:
    c_oof = optimal_rmspe_multiplier(y_train, oof_preds[m])
    oof_cal[m] = c_oof * oof_preds[m]
    test_cal[m] = c_oof * test_preds[m]
    print(
        f"{m:<22} (c*={c_oof:.4f}): "
        f"KFold={rmspe(y_train, oof_cal[m]):.5f} | "
        f"Holdout_ID={rmspe(y_train[id_holdout_mask], oof_cal[m][id_holdout_mask]):.5f}"
    )

# 8. BLEND SLSQP REGULARIZADO (4 ÁRVORES + KNN)
OOF_MAT = np.column_stack([oof_cal[m] for m in model_names])
TEST_MAT = np.column_stack([test_cal[m] for m in model_names])

def loss_blend(w):
    w = w / np.sum(w)
    return rmspe(y_train, OOF_MAT @ w) + 0.001 * np.sum(w ** 2)

init_w = np.ones(len(model_names)) / len(model_names)
res_blend = minimize(loss_blend, init_w, method="SLSQP", bounds=[(0, 1)] * len(model_names))
w_blend = res_blend.x / np.sum(res_blend.x)

print("\nPesos do Blend V7 (Árvores + KNN):")
for name, weight in zip(model_names, w_blend):
    print(f"  {name:<22}: {weight:.3f}")

oof_blend = OOF_MAT @ w_blend
test_blend = TEST_MAT @ w_blend

# 9. PÓS-PROCESSAMENTO DE EQUIVALÊNCIA PONDERADO PELA CONSISTÊNCIA DO GRUPO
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
        m_bs = ~np.isnan(oof_eq_base)
        m_ex = ~np.isnan(oof_eq_exata)
        w_bs = a_bs * oof_eq_base_conf[m_bs]
        w_ex = a_ex * oof_eq_exata_conf[m_ex]
        cand[m_bs] = w_bs * oof_eq_base[m_bs] + (1.0 - w_bs) * cand[m_bs]
        cand[m_ex] = w_ex * oof_eq_exata[m_ex] + (1.0 - w_ex) * cand[m_ex]
        sc = rmspe(y_train, cand)
        if sc < best_eq_score:
            best_eq_score = sc
            best_eq_w = (a_ex, a_bs)

a_ex, a_bs = best_eq_w

oof_final = oof_blend.copy()
m_bs_o = ~np.isnan(oof_eq_base)
m_ex_o = ~np.isnan(oof_eq_exata)
oof_final[m_bs_o] = (a_bs * oof_eq_base_conf[m_bs_o]) * oof_eq_base[m_bs_o] + (1.0 - a_bs * oof_eq_base_conf[m_bs_o]) * oof_final[m_bs_o]
oof_final[m_ex_o] = (a_ex * oof_eq_exata_conf[m_ex_o]) * oof_eq_exata[m_ex_o] + (1.0 - a_ex * oof_eq_exata_conf[m_ex_o]) * oof_final[m_ex_o]

preds_final = test_blend.copy()
m_bs_t = ~np.isnan(test_eq_base)
m_ex_t = ~np.isnan(test_eq_exata)
preds_final[m_bs_t] = (a_bs * test_eq_base_conf[m_bs_t]) * test_eq_base[m_bs_t] + (1.0 - a_bs * test_eq_base_conf[m_bs_t]) * preds_final[m_bs_t]
preds_final[m_ex_t] = (a_ex * test_eq_exata_conf[m_ex_t]) * test_eq_exata[m_ex_t] + (1.0 - a_ex * test_eq_exata_conf[m_ex_t]) * preds_final[m_ex_t]

print("\n=== RESUMO FINAL V7 ===")
print(f"Blend V7 Puro (Árvores + KNN)      : KFold={rmspe(y_train, oof_blend):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_blend[id_holdout_mask]):.5f}")
print(f"V7 Final (+ Equival. Consistência) : KFold={rmspe(y_train, oof_final):.5f} | Holdout_ID={rmspe(y_train[id_holdout_mask], oof_final[id_holdout_mask]):.5f} (exata={a_ex:.2f}, base={a_bs:.2f})")

sub = pd.DataFrame({
    "Id": test["Id"],
    "preco": np.clip(preds_final, 50_000, None)
})
sub.to_csv("submissao_imoveis_v7.csv", index=False)
print("\nArquivo 'submissao_imoveis_v7.csv' gerado com sucesso!")