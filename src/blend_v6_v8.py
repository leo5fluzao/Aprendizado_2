import numpy as np
import pandas as pd

v6 = pd.read_csv("submissao_imoveis_v6-2.csv").sort_values("Id").reset_index(drop=True)
v8 = pd.read_csv("submissao_imoveis_v8.csv").sort_values("Id").reset_index(drop=True)

assert (v6["Id"].values == v8["Id"].values).all(), "IDs não coincidem!"

# Diagnóstico rápido de divergência entre as duas arquiteturas
diff_pct = np.abs(v6["preco"] - v8["preco"]) / ((v6["preco"] + v8["preco"]) / 2.0)
print(f"Correlação (log-preço) : {np.corrcoef(np.log1p(v6['preco']), np.log1p(v8['preco']))[0, 1]:.5f}")
print(f"Diferença mediana (%)  : {np.median(diff_pct) * 100:.2f}%")
print(f"Diferença p95 (%)      : {np.percentile(diff_pct, 95) * 100:.2f}%")
print(f"Diferença máxima (%)   : {np.max(diff_pct) * 100:.2f}%")

# Blend 50/50 (média aritmética simples para evitar overfitting)
blend = pd.DataFrame({
    "Id": v6["Id"],
    "preco": 0.5 * v6["preco"] + 0.5 * v8["preco"]
})
blend.to_csv("submissao_imoveis_blend_v6_v8.csv", index=False)
print("\nArquivo 'submissao_imoveis_blend_v6_v8.csv' gerado com sucesso!")