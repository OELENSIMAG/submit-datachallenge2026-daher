"""The team's original RUL script, kept as written except for 4 fixes needed to run it:
  1. read_parquet falls back to polars (pyarrow 19 cannot read train.parquet here);
  2. typo `reset_indedrop=True)` -> `reset_index(drop=True)`;
  3. plt.show() -> savefig (headless run); outputs go to experiments/rul/;
  4. paths are relative to the repo root.
Run from the repo root: python -m src.rul.original_script
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import invgauss  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/rul"
OUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. CHARGEMENT DES DONNEES
# ============================================================
try:
    df = pd.read_parquet(ROOT / "train.parquet")
except OSError:  # fix 1
    import polars
    df = polars.read_parquet(ROOT / "train.parquet").to_pandas()

CELL_COL = "cell_id"
DOMAIN_COL = "domain_id"
EFC_COL = "EFC"
SOH_COL = "soh_pct"

SOH_EOL = 80
D_EOL = 1 - SOH_EOL / 100

print("Nombre de batteries :", df[CELL_COL].nunique())
print("Nombre de domaines :", df[DOMAIN_COL].nunique())
print(df[SOH_COL].describe())

# ============================================================
# 2. CALCUL DE LA DEGRADATION
# ============================================================
df["D"] = 1 - df[SOH_COL] / 100
df = df.sort_values([CELL_COL, EFC_COL]).copy()
df["delta_D"] = df.groupby(CELL_COL)["D"].diff()
df["delta_EFC_calc"] = df.groupby(CELL_COL)[EFC_COL].diff()
print("\nComparaison des incréments :")
print(df[["delta_EFC", "delta_EFC_calc"]].describe())

# ============================================================
# 3. ESTIMATION DES PARAMETRES DU MOUVEMENT BROWNIEN
# ============================================================
increments = df[(df["delta_EFC_calc"] > 0) & df["delta_D"].notna()].copy()
theta_hat = increments["delta_D"].sum() / increments["delta_EFC_calc"].sum()
increments["residual"] = increments["delta_D"] - theta_hat * increments["delta_EFC_calc"]
sigma2_hat = np.mean(increments["residual"] ** 2 / increments["delta_EFC_calc"])
sigma_hat = np.sqrt(sigma2_hat)
print("\n========== RESULTATS GLOBAUX ==========")
print("Theta :", theta_hat)
print("Sigma² :", sigma2_hat)
print("Sigma :", sigma_hat)
print("Nombre d'incréments :", len(increments))

# ============================================================
# 4. EXAMEN D'UNE BATTERIE
# ============================================================
cell = df[CELL_COL].iloc[0]
sample = df[df[CELL_COL] == cell].sort_values(EFC_COL)
print("\nObservations de la batterie :", cell)
print(sample[[CELL_COL, DOMAIN_COL, EFC_COL, SOH_COL, "soh_last_cu", "EFC_last_cu", "has_cu",
              "delta_EFC"]].head(30).to_string(index=False))
print("\nSOH distincts :", sample[SOH_COL].nunique())
print("\nProportion has_cu :")
print(sample["has_cu"].value_counts(normalize=True))
plt.figure(figsize=(10, 5))
plt.plot(sample[EFC_COL], sample[SOH_COL], marker=".")
plt.axhline(SOH_EOL, linestyle="--", label="Seuil EOL 80 %")
plt.xlabel("EFC")
plt.ylabel("SOH ")
plt.title(f"Evolution du SOH - {cell}")
plt.legend()
plt.grid()
plt.savefig(OUT / "original_example_cell.png", dpi=120)  # fix 3

# ============================================================
# 5. EXTRACTION DES BATTERIES AVEC SOH > 80 %
# ============================================================
last = df.sort_values([CELL_COL, EFC_COL]).groupby(CELL_COL).tail(1).copy()
last = last[last[SOH_COL] > SOH_EOL].copy()
print("\nNombre de batteries avec SOH > 80 % :", len(last))
last["D_current"] = 1 - last[SOH_COL] / 100
last["remaining_degradation"] = D_EOL - last["D_current"]


# ============================================================
# 6. PREDICTION DE LA RUL
# ============================================================
def predict_rul(row):
    a = row["remaining_degradation"]
    if a <= 0:
        return pd.Series({"RUL_mean": 0.0, "RUL_median": 0.0, "RUL_q05": 0.0, "RUL_q95": 0.0})
    mu_ig = a / theta_hat
    lambda_ig = a ** 2 / sigma2_hat
    scipy_mu = mu_ig / lambda_ig
    scipy_scale = lambda_ig
    distribution = invgauss(mu=scipy_mu, scale=scipy_scale)
    return pd.Series({"RUL_mean": mu_ig, "RUL_median": distribution.median(),
                      "RUL_q05": distribution.ppf(0.05), "RUL_q95": distribution.ppf(0.95)})


rul_results = last.apply(predict_rul, axis=1)
last[["RUL_mean", "RUL_median", "RUL_q05", "RUL_q95"]] = rul_results

# ============================================================
# 7. AFFICHAGE DES RESULTATS
# ============================================================
columns_to_display = [CELL_COL, DOMAIN_COL, EFC_COL, SOH_COL, "RUL_mean", "RUL_median", "RUL_q05",
                      "RUL_q95"]
print("\n========== PREDICTIONS RUL ==========")
print(last[columns_to_display].head(20).to_string(index=False))
print("\nStatistiques des RUL :")
print(last[["RUL_mean", "RUL_median", "RUL_q05", "RUL_q95"]].describe())

# ============================================================
# 8. SAUVEGARDE
# ============================================================
last[columns_to_display].to_csv(OUT / "rul_predictions.csv", index=False)
print("\nFichier rul_predictions.csv sauvegardé.")

SOH_EOL = 80
LANDMARKS = [95, 90, 85]
df_eval = df.sort_values(["cell_id", "EFC"]).copy()


def interpolate_efc(group, target_soh):
    """EFC auquel la batterie atteint target_soh, par interpolation entre deux observations."""
    group = group.sort_values("EFC").reset_index(drop=True)  # fix 2
    for i in range(1, len(group)):
        soh_before = group.loc[i - 1, "soh_pct"]
        soh_after = group.loc[i, "soh_pct"]
        if soh_before > target_soh and soh_after <= target_soh:
            efc_before = group.loc[i - 1, "EFC"]
            efc_after = group.loc[i, "EFC"]
            return efc_before + (target_soh - soh_before) * (efc_after - efc_before) / (soh_after - soh_before)
    return None


results = []
for cell_id, group in df_eval.groupby("cell_id"):
    group = group.sort_values("EFC").reset_index(drop=True)
    efc_eol_gt = interpolate_efc(group, SOH_EOL)
    if efc_eol_gt is None:
        continue
    for landmark_soh in LANDMARKS:
        efc_landmark = interpolate_efc(group, landmark_soh)
        if efc_landmark is None:
            continue
        rul_gt = efc_eol_gt - efc_landmark
        if rul_gt <= 0:
            continue
        remaining_degradation = (landmark_soh - SOH_EOL) / 100
        mu_ig = remaining_degradation / theta_hat
        lambda_ig = remaining_degradation ** 2 / sigma2_hat
        distribution = invgauss(mu=mu_ig / lambda_ig, scale=lambda_ig)
        results.append({
            "cell_id": cell_id, "landmark_soh": landmark_soh, "EFC_landmark": efc_landmark,
            "EFC_EOL_GT": efc_eol_gt, "RUL_GT": rul_gt,
            "RUL_pred_mean": distribution.mean(), "RUL_pred_median": distribution.median(),
            "RUL_q05": distribution.ppf(0.05), "RUL_q95": distribution.ppf(0.95)})

results_df = pd.DataFrame(results)
print(results_df.head(10))
print("\nNombre de prédictions :", len(results_df))
results_df.to_csv(OUT / "original_landmark_results.csv", index=False)
