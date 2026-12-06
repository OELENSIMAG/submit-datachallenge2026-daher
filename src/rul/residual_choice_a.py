"""Modélisation non-gaussienne des résidus LightGBM soh_hybrid pour la RUL probabiliste.

Remplace les deux hypothèses naïves :
  - Ancienne échelle : sigma(De) = a + b * De  (avec filtre futur biaisé soh_target > 80 %)
  - Ancienne loi     : Z = e / sigma ~ N(0, 1)

Par deux hypothèses physiques et statistiques validées sur les 2 131 430 paires CV :
  1. Échelle double causale depuis le dernier Check-Up :
         sigma(o, De) = a + b1 * (EFC_o - EFC_last_cu) + b2 * De     (a > 0, b1 >= 0, b2 >= 0)
  2. Loi leptokurtique (Choix A) sur Z = (SoH_vrai - SoH_prédit) / sigma(o, De) :
       - Choix A1 : Loi de Laplace Asymétrique AL(kappa, loc, scale)
       - Choix A2 : Loi de Student-t T(nu, loc, scale)

Exécution depuis la racine du dépôt :
    python -m src.rul.residual_choice_a
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln

from .hybrid import EXP, FEATURES, GRID
from .wiener import SOH_EOL, build_cells, crossing_efc, folds, landmark_pairs

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "docs" / "figures_rul_hybrid"
Z90 = 1.6448536269514722


def find_train_parquet() -> Path:
    for candidate in (ROOT / "train.parquet", ROOT.parent / "train.parquet"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("train.parquet introuvable à la racine du repo ou dans le dossier parent.")


def read_train_df() -> pd.DataFrame:
    pq = find_train_parquet()
    try:
        return pd.read_parquet(pq)
    except OSError:
        import polars
        return polars.read_parquet(pq).to_pandas()


def load_enriched_cv_residuals(residuals_path: Path | None = None) -> pd.DataFrame:
    """Charge cv_residuals.parquet et enrichit si nécessaire avec cu_age et soh_last_cu."""
    p = residuals_path or (EXP / "cv_residuals.parquet")
    r = pd.read_parquet(p)
    if {"cu_age", "soh_last_cu", "soh_target", "efc_origin"}.issubset(r.columns):
        return r

    d = read_train_df()
    eo, cu_age, slcu, st = [], [], [], []
    for c, _ in r.groupby("cell", sort=False):
        x = d[d["cell_id"] == c].sort_values("EFC")
        efc = x["EFC"].to_numpy(float)
        soh = x["soh_pct"].to_numpy(float)
        has_cu = x["has_cu"].to_numpy(bool)
        efc_lcu = x["EFC_last_cu"].to_numpy(float)
        soh_lcu = x["soh_last_cu"].to_numpy(float)
        for o in range(0, len(efc), 8):
            t = np.arange(o + 8, len(efc), 8)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            lcu_o = efc_lcu[o] if (has_cu[o] and np.isfinite(efc_lcu[o])) else 0.0
            slcu_o = soh_lcu[o] if (has_cu[o] and np.isfinite(soh_lcu[o])) else 100.0
            eo.extend([efc[o]] * len(t))
            cu_age.extend([max(0.0, efc[o] - lcu_o)] * len(t))
            slcu.extend([slcu_o] * len(t))
            st.extend(soh[t].tolist())

    return r.assign(
        efc_origin=np.asarray(eo, dtype=np.float32),
        cu_age=np.asarray(cu_age, dtype=np.float32),
        soh_last_cu=np.asarray(slcu, dtype=np.float32),
        soh_target=np.asarray(st, dtype=np.float32),
    )


def fit_sigma_cu_horizon(df_res: pd.DataFrame) -> dict[str, float]:
    """Ajuste sigma(o, De) = a + b1*(EFC_o - EFC_last_cu) + b2*De par NNLS sur pavage 2D macro-cellule."""
    h_edges = np.r_[0.0, np.geomspace(10.0, 5000.0, 12)]
    cu_edges = np.array([-0.1, 5.0, 20.0, 50.0, 100.0, 5000.0])

    tmp = df_res.assign(
        h_bin=pd.cut(df_res["h"], h_edges),
        cu_bin=pd.cut(df_res["cu_age"], cu_edges),
    )
    per_cell = (
        tmp.groupby(["cu_bin", "h_bin", "cell"], observed=True)
        .agg(
            mae=("err", lambda s: float(np.mean(np.abs(s)))),
            cu_mid=("cu_age", "mean"),
            h_mid=("h", "mean"),
        )
        .reset_index()
    )
    g = (
        per_cell.groupby(["cu_bin", "h_bin"], observed=True)
        .agg(
            mae=("mae", "mean"),
            cu_mid=("cu_mid", "mean"),
            h_mid=("h_mid", "mean"),
            cells=("cell", "nunique"),
        )
        .reset_index()
    )
    g = g[g["cells"] >= 5]

    target_sig = g["mae"].to_numpy(float) * np.sqrt(np.pi / 2.0)
    wts = np.sqrt(g["cells"].to_numpy(float))
    B = np.column_stack([np.ones(len(g)), g["cu_mid"].to_numpy(float), g["h_mid"].to_numpy(float)])
    B_scaled = B * (wts / target_sig)[:, None]
    a, b1, b2 = optimize.nnls(B_scaled, wts)[0]
    return {"a": float(max(a, 1e-3)), "b1_cu_age": float(b1), "b2_delta_e": float(b2)}


def fit_choice_a_laws(z: np.ndarray) -> dict[str, dict[str, float]]:
    """Ajuste par Maximum de Vraisemblance analytique Laplace Asymétrique (A1) et Student-t (A2)."""
    def nll_al(p):
        lkap, loc, lsc = p
        kap, sc = np.exp(lkap), np.exp(lsc)
        u = (z - loc) / sc
        au = np.sqrt(u * u + 1e-8)
        loss_u = np.where(u >= 0.0, au * kap, au / kap)
        return float(-np.mean(np.log(kap / (1.0 + kap * kap)) - lsc - loss_u))

    res_al = optimize.minimize(nll_al, [0.0, 0.0, np.log(0.5)], method="BFGS")
    kap, loc_al, sc_al = float(np.exp(res_al.x[0])), float(res_al.x[1]), float(np.exp(res_al.x[2]))

    def nll_t(p):
        lnu, loc, lsc = p
        nu = 1.8 + np.exp(lnu)
        sc = np.exp(lsc)
        u = (z - loc) / sc
        logp = (
            gammaln(0.5 * (nu + 1.0))
            - gammaln(0.5 * nu)
            - 0.5 * np.log(np.pi * nu)
            - lsc
            - 0.5 * (nu + 1.0) * np.log1p((u * u) / nu)
        )
        return float(-np.mean(logp))

    res_t = optimize.minimize(nll_t, [np.log(0.5), 0.0, np.log(0.4)], method="BFGS")
    nu, loc_t, sc_t = float(1.8 + np.exp(res_t.x[0])), float(res_t.x[1]), float(np.exp(res_t.x[2]))

    return {
        "laplace_asymmetric": {"kappa": kap, "loc": loc_al, "scale": sc_al},
        "student_t": {"df": nu, "loc": loc_t, "scale": sc_t},
    }


def survival_and_rul(
    efc_o: float,
    efc_last_cu: float,
    delta_e: np.ndarray,
    s_hat: np.ndarray,
    sigma_params: dict[str, float],
    law_name: str = "laplace_asymmetric",
    law_params: dict[str, float] | None = None,
    soh_threshold: float = SOH_EOL,
) -> dict[str, object]:
    """Calcule la courbe de survie S(De), la bande [5%-95%] et les quantiles RUL (95%, 90%, 50%, 5%)."""
    u_o = max(0.0, float(efc_o) - float(efc_last_cu))
    s_mono = np.minimum.accumulate(np.asarray(s_hat, dtype=float))
    sig = sigma_params["a"] + sigma_params["b1_cu_age"] * u_o + sigma_params["b2_delta_e"] * delta_e

    if law_name == "laplace_asymmetric":
        dist = stats.laplace_asymmetric(
            kappa=law_params["kappa"], loc=law_params["loc"], scale=law_params["scale"]
        )
    elif law_name == "student_t":
        dist = stats.t(df=law_params["df"], loc=law_params["loc"], scale=law_params["scale"])
    else:
        dist = stats.norm(0.0, 1.0)

    S = np.minimum.accumulate(dist.sf((soh_threshold - s_mono) / sig))

    def invert_survival(prob_level: float) -> float:
        if S[0] <= prob_level:
            return 0.0
        if S[-1] >= prob_level:
            return float(delta_e[-1])
        k = int(np.flatnonzero(S <= prob_level)[0])
        s0, s1 = S[k - 1], S[k]
        e0, e1 = delta_e[k - 1], delta_e[k]
        return float(e0 + (s0 - prob_level) / max(s0 - s1, 1e-12) * (e1 - e0))

    return {
        "sigma": sig,
        "survival": S,
        "soh_low95": s_mono + sig * float(dist.ppf(0.05)),
        "soh_high95": s_mono + sig * float(dist.ppf(0.95)),
        "rul_q05_safety95": invert_survival(0.95),
        "rul_q10_safety90": invert_survival(0.90),
        "rul_median50": invert_survival(0.50),
        "rul_q95_optimistic": invert_survival(0.05),
    }


def evaluate_landmarks_oof(r_all: pd.DataFrame) -> pd.DataFrame:
    """Évalue hors-échantillon (5-fold CV) la nouvelle RUL probabiliste sur les 378 landmarks (95%, 90%, 85%)."""
    curves_path = EXP / "landmark_curves.npz"
    if not curves_path.exists():
        return pd.DataFrame()

    df = read_train_df()
    cells = build_cells(df)
    fold_arr = folds(cells)
    pairs = landmark_pairs(cells)
    curves = np.load(curves_path)
    raw_by_cell = {c: x.sort_values("EFC").reset_index(drop=True) for c, x in df.groupby("cell_id")}

    # Fit out-of-fold parameters strictly on the 4 training folds for each test fold k
    fold_models = {}
    for k in range(5):
        r_tr = r_all[(r_all["fold"] != k) & (r_all["soh_last_cu"] > 80.0)]
        sp = fit_sigma_cu_horizon(r_tr)
        sig_tr = sp["a"] + sp["b1_cu_age"] * r_tr["cu_age"].to_numpy(float) + sp["b2_delta_e"] * r_tr["h"].to_numpy(float)
        lp = fit_choice_a_laws(r_tr["err"].to_numpy(float) / sig_tr)
        fold_models[k] = (sp, lp)

    records = []
    for row in pairs.itertuples():
        c = cells[row.i]
        cid = c["cell"]
        k = int(fold_arr[row.i])
        sp, lp = fold_models[k]

        x_df = raw_by_cell[cid]
        efc = x_df["EFC"].to_numpy(float)
        o = min(int(np.searchsorted(efc, row.efc_landmark)), len(efc) - 1)
        efc_o = float(efc[o])
        has_cu = bool(x_df["has_cu"].iloc[o])
        efc_lcu = float(x_df["EFC_last_cu"].iloc[o]) if (has_cu and np.isfinite(x_df["EFC_last_cu"].iloc[o])) else 0.0
        s_hat = curves[f"{cid}|{row.landmark}"]

        for variant, law_key in [
            ("H5_cu_age_laplace_asym", "laplace_asymmetric"),
            ("H6_cu_age_student_t", "student_t"),
        ]:
            res = survival_and_rul(efc_o, efc_lcu, GRID, s_hat, sp, law_key, lp[law_key])
            records.append({
                "cell": cid,
                "landmark": float(row.landmark),
                "rul_true": float(row.rul_true),
                "variant": variant,
                "q05": res["rul_q05_safety95"],
                "median": res["rul_median50"],
                "q95": res["rul_q95_optimistic"],
            })

    pred_df = pd.DataFrame(records)
    summary_rows = []
    for variant, grp_v in pred_df.groupby("variant", sort=False):
        for lm_label, grp in [*grp_v.groupby("landmark"), ("all", grp_v)]:
            ae = (grp["median"] - grp["rul_true"]).abs()
            ape = ae / grp["rul_true"].clip(lower=1.0)
            inside90 = (grp["rul_true"] >= grp["q05"]) & (grp["rul_true"] <= grp["q95"])
            above_q05 = grp["rul_true"] >= grp["q05"]
            summary_rows.append({
                "variant": variant,
                "landmark": str(lm_label),
                "n": len(grp),
                "mae": round(float(ae.mean()), 2),
                "median_ae": round(float(ae.median()), 2),
                "median_ape": round(float(ape.median()), 4),
                "coverage_90_interval": round(float(inside90.mean()), 4),
                "safety_95_lower_cov": round(float(above_q05.mean()), 4),
                "median_width_90": round(float((grp["q95"] - grp["q05"]).median()), 1),
            })
    return pd.DataFrame(summary_rows)


def plot_histogram_and_qq(df_sub: pd.DataFrame, sp: dict, lp: dict, title_tag: str, out_path: Path) -> dict:
    sig = sp["a"] + sp["b1_cu_age"] * df_sub["cu_age"].to_numpy(float) + sp["b2_delta_e"] * df_sub["h"].to_numpy(float)
    z = df_sub["err"].to_numpy(float) / sig

    al_p = lp["laplace_asymmetric"]
    st_p = lp["student_t"]
    dist_al = stats.laplace_asymmetric(al_p["kappa"], loc=al_p["loc"], scale=al_p["scale"])
    dist_st = stats.t(df=st_p["df"], loc=st_p["loc"], scale=st_p["scale"])

    cov_1645 = float((np.abs(z) <= Z90).mean())
    beyond_4 = float((np.abs(z) > 4.0).mean())
    tail4_al = float(dist_al.cdf(-4.0) + dist_al.sf(4.0))
    tail4_st = float(dist_st.cdf(-4.0) + dist_st.sf(4.0))

    cov95_norm = float((z > stats.norm.ppf(0.05)).mean())
    cov95_al = float((z > dist_al.ppf(0.05)).mean())
    cov95_st = float((z > dist_st.ppf(0.05)).mean())

    plt.rcParams.update({
        "figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "font.size": 9.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))

    ax = axes[0]
    bins = np.linspace(-10.0, 10.0, 121)
    dens, _ = np.histogram(z, bins=bins, density=True)
    ax.bar(bins[:-1], dens, width=np.diff(bins), align="edge", color="#bdbdbd", edgecolor="white", linewidth=0.35,
           label=r"Résidus $z = e / \sigma(o, \Delta e)$ (LightGBM 5-fold CV)")

    xg = np.linspace(-10.0, 10.0, 600)
    ax.plot(xg, stats.norm.pdf(xg), color="#1f77b4", linestyle="--", linewidth=1.9, label="Ancienne hyp. : N(0, 1)")
    ax.plot(xg, dist_al.pdf(xg), color="#d62728", linewidth=2.3,
            label=f"Choix A1 : Laplace Asym. (κ={al_p['kappa']:.2f}, s={al_p['scale']:.2f})")
    ax.plot(xg, dist_st.pdf(xg), color="#2ca02c", linewidth=2.3,
            label=f"Choix A2 : Student-t (ν={st_p['df']:.2f}, s={st_p['scale']:.2f})")

    ax.set_yscale("log")
    ax.set_xlim(-10, 10)
    ax.set_ylim(1e-5, 2.5)
    ax.set_xlabel("z = (SoH_vrai − SoH_prédit) / σ(o, Δe)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title(
        f"Histogram, σ = {sp['a']:.2f} + {sp['b1_cu_age']:.4f}·(EFC_o − EFC_cu) + {sp['b2_delta_e']:.4f}·Δe\n"
        f"{cov_1645*100:.1f}% inside ±1.645 | |z| > 4 : réel {beyond_4*100:.2f}% (Student {tail4_st*100:.2f}%, Laplace {tail4_al*100:.2f}%, Norm. 0.01%)",
        fontsize=9.2, fontweight="bold", loc="left",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.4, frameon=False)

    ax2 = axes[1]
    probs = np.r_[np.geomspace(1e-4, 0.01, 45), np.linspace(0.01, 0.99, 160)[1:-1], 1.0 - np.geomspace(0.01, 1e-4, 45)]
    emp_q = np.quantile(z, probs)
    ax2.plot([-8, 8], [-8, 8], color="black", linestyle=":", linewidth=1.3, label="Fit parfait (y = x)")
    ax2.plot(stats.norm.ppf(probs), emp_q, color="#1f77b4", linestyle="--", linewidth=1.9, label="Q-Q vs Normale N(0, 1)")
    ax2.plot(dist_al.ppf(probs), emp_q, color="#d62728", linewidth=2.2, label="Q-Q vs Laplace Asymétrique")
    ax2.plot(dist_st.ppf(probs), emp_q, color="#2ca02c", linewidth=2.2, label="Q-Q vs Student-t")
    ax2.set_xlim(-8, 8)
    ax2.set_ylim(-8, 8)
    ax2.set_xlabel("Quantile théorique de la loi testée")
    ax2.set_ylabel("Quantile empirique observé de z")
    ax2.set_title(
        f"Q-Q Plot comparatif & Calibration sécurité 95 %\n"
        f"Couverture réelle à 95 % : Laplace {cov95_al*100:.1f}% | Student {cov95_st*100:.1f}% | Normale {cov95_norm*100:.1f}%",
        fontsize=9.2, fontweight="bold", loc="left",
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.4, frameon=False)

    fig.suptitle(title_tag, fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_pairs": int(len(df_sub)),
        "inside_pm1645": cov_1645,
        "beyond_pm4": beyond_4,
        "cov95_laplace_asymmetric": cov95_al,
        "cov95_student_t": cov95_st,
        "cov95_normal": cov95_norm,
    }


def plot_case_studies(sp_nofilter: dict, lp_nofilter: dict) -> None:
    """Génère les figures 18 (Go/No-Go + RUL 95%) et 19 (Comparaison Gaussienne initiale vs Nouveau)."""
    from src.soh_hybrid.model import Model

    df = read_train_df().sort_values(["cell_id", "point_index"]).reset_index(drop=True)
    model = Model("soh_hybrid")
    cid = "cell_47ec3138ea08449d"
    c_df = df[df["cell_id"] == cid].sort_values("point_index").reset_index(drop=True)
    efc_all = c_df["EFC"].to_numpy(float)
    soh_all = c_df["soh_pct"].to_numpy(float)
    efc_eol_true = float(crossing_efc(efc_all, soh_all, SOH_EOL))

    o_idx = 260
    history_df = c_df.iloc[: o_idx + 1][FEATURES].copy()
    efc_o = float(history_df["EFC"].iloc[-1])
    efc_lcu = float(history_df["EFC_last_cu"].iloc[-1])
    rul_true = efc_eol_true - efc_o

    delta_e = np.arange(1.0, 900.0, 2.0)
    target_efc = efc_o + delta_e
    s_hat = np.minimum.accumulate(model.predict(history_df, target_efc))

    res_new = survival_and_rul(
        efc_o, efc_lcu, delta_e, s_hat, sp_nofilter, "laplace_asymmetric", lp_nofilter["laplace_asymmetric"]
    )
    S_new = res_new["survival"]
    rul_95_new = res_new["rul_q05_safety95"]
    rul_50_new = res_new["rul_median50"]

    # Figure 18: Go/No-Go & Safety RUL
    m_go, m_nogo = 350.0, 430.0
    s_m1 = float(np.interp(m_go, delta_e, S_new))
    s_m2 = float(np.interp(m_nogo, delta_e, S_new))

    past = c_df.iloc[: o_idx + 1]
    fut = c_df.iloc[o_idx:]
    cu_past = past[["EFC_last_cu", "soh_last_cu"]].drop_duplicates()

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.3))
    ax = axes[0]
    ax.plot(past["EFC"], past["soh_pct"], color="black", linewidth=2.2, label="Passé réel")
    ax.plot(fut["EFC"], fut["soh_pct"], color="black", linestyle=":", linewidth=2.0, label="Futur réel (caché au modèle)")
    ax.scatter(cu_past["EFC_last_cu"], cu_past["soh_last_cu"], color="crimson", s=40, zorder=5, label="Check-Ups connus")
    ax.axvline(efc_o, color="#555555", linestyle="--", linewidth=1.2, label=f"Aujourd'hui (EFC={efc_o:.0f})")
    ax.plot(target_efc, s_hat, color="#1f77b4", linewidth=2.3, label=r"Prévision LightGBM $\hat{s}(\Delta e)$")
    ax.fill_between(target_efc, res_new["soh_low95"], res_new["soh_high95"], color="#1f77b4", alpha=0.18, label="Bande de confiance [5% – 95%]")
    ax.plot(target_efc, res_new["soh_low95"], color="#d62728", linestyle="--", linewidth=1.6, label="Borne basse sécurité 95 %")
    ax.axhline(80.0, color="crimson", linewidth=1.2, alpha=0.8)
    ax.set_xlim(0, efc_all.max() + 30)
    ax.set_ylim(72, 102)
    ax.set_xlabel("Cycles complets équivalents (EFC)")
    ax.set_ylabel("State of Health — SoH (%)")
    ax.set_title(f"1. Prévision SoH & Borne basse sécurité 95 % (`{cid}`)", fontweight="bold")
    ax.legend(fontsize=8.1, loc="lower left")

    ax2 = axes[1]
    ax2.plot(delta_e, S_new * 100.0, color="#1f77b4", linewidth=2.6, label=r"Courbe de survie $S(\Delta e) = \mathbb{P}(\mathrm{SoH} > 80\%)$")
    ax2.axhline(95.0, color="#d62728", linestyle="--", linewidth=1.3, label="Seuil sécurité exigé (95 %)")
    ax2.axhline(50.0, color="gray", linestyle=":", linewidth=1.1, label="Médiane (50 %)")
    ax2.axvline(rul_95_new, color="#d62728", linewidth=1.8, label=f"RUL sécurité 95 % = {rul_95_new:.0f} cyc")
    ax2.axvline(rul_50_new, color="#1f77b4", linestyle="-.", linewidth=1.6, label=f"RUL médiane 50 % = {rul_50_new:.0f} cyc")
    ax2.axvline(rul_true, color="black", linewidth=2.0, label=f"Vraie RUL réelle = {rul_true:.0f} cyc")
    ax2.scatter([m_go], [s_m1 * 100.0], color="#2ca02c", s=85, zorder=6, label=f"Vol {m_go:.0f} cyc : {s_m1*100:.1f}% ≥ 95% (GO)")
    ax2.scatter([m_nogo], [s_m2 * 100.0], color="#ff7f0e", s=85, zorder=6, label=f"Vol {m_nogo:.0f} cyc : {s_m2*100:.1f}% < 95% (NO-GO)")
    ax2.set_xlim(300, 520)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Cycles futurs Δe à partir d'aujourd'hui")
    ax2.set_ylabel("Probabilité de survie S(Δe) (%)")
    ax2.set_title("2. Zoom zone critique : Décision Go / No-Go & RUL 95 %", fontweight="bold")
    ax2.legend(fontsize=8.0, loc="lower left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "18_gonogo_et_rul_securite_nouveau_modele.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 19: Initial Gaussian hypothesis vs New model
    a_init, b_init = 2.466040428136596, -0.000460775171412796
    sig_gauss = np.maximum(a_init + b_init * delta_e, 0.1)
    S_gauss = np.minimum.accumulate(stats.norm.cdf((s_hat - 80.0) / sig_gauss))
    soh_low95_g = s_hat + sig_gauss * stats.norm.ppf(0.05)
    soh_high95_g = s_hat + sig_gauss * stats.norm.ppf(0.95)
    k_g = int(np.flatnonzero(S_gauss <= 0.95)[0])
    rul_95_g = float(delta_e[k_g - 1] + (S_gauss[k_g - 1] - 0.95) / max(S_gauss[k_g - 1] - S_gauss[k_g], 1e-12) * (delta_e[k_g] - delta_e[k_g - 1]))

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.3))
    ax = axes[0]
    ax.plot(past["EFC"], past["soh_pct"], color="black", linewidth=2.2, label="Passé réel")
    ax.plot(fut["EFC"], fut["soh_pct"], color="black", linestyle=":", linewidth=2.0, label="Futur réel (caché au modèle)")
    ax.scatter(cu_past["EFC_last_cu"], cu_past["soh_last_cu"], color="crimson", s=40, zorder=5, label="Check-Ups connus")
    ax.axvline(efc_o, color="#555555", linestyle="--", linewidth=1.2, label=f"Aujourd'hui (EFC={efc_o:.0f})")
    ax.plot(target_efc, s_hat, color="#1f77b4", linewidth=2.3, label=r"Prévision LightGBM $\hat{s}(\Delta e)$")
    ax.fill_between(target_efc, soh_low95_g, soh_high95_g, color="#ff7f0e", alpha=0.20, label="Bande Gaussienne init. [5% – 95%]")
    ax.plot(target_efc, soh_low95_g, color="#d62728", linestyle="--", linewidth=2.0, label="Borne basse 95 % Gaussienne init.")
    ax.plot(target_efc, res_new["soh_low95"], color="#2ca02c", linestyle="-.", linewidth=1.5, alpha=0.85, label="Nouvelle borne 95 % (Laplace + CU)")
    ax.axhline(80.0, color="crimson", linewidth=1.2, alpha=0.8)
    ax.set_xlim(0, efc_all.max() + 30)
    ax.set_ylim(72, 102)
    ax.set_xlabel("Cycles complets équivalents (EFC)")
    ax.set_ylabel("State of Health — SoH (%)")
    ax.set_title(r"1. Hypothèse Gaussienne du début ($\sigma = 2.47 - 0.00046\,\Delta e$)", fontweight="bold")
    ax.legend(fontsize=7.9, loc="lower left")

    ax2 = axes[1]
    ax2.plot(delta_e, S_gauss * 100.0, color="#ff7f0e", linewidth=2.6, label=r"$S(\Delta e)$ Gaussienne initiale $\Phi((\hat{s}-80)/\sigma)$")
    ax2.plot(delta_e, S_new * 100.0, color="#2ca02c", linestyle="-.", linewidth=1.7, alpha=0.85, label=r"$S(\Delta e)$ Nouveau modèle (Laplace + CU)")
    ax2.axhline(95.0, color="#d62728", linestyle="--", linewidth=1.3, label="Seuil sécurité exigé (95 %)")
    ax2.axhline(50.0, color="gray", linestyle=":", linewidth=1.1)
    ax2.axvline(rul_95_g, color="#d62728", linewidth=1.9, label=f"RUL 95 % Gaussienne init = {rul_95_g:.0f} cyc")
    ax2.axvline(rul_95_new, color="#2ca02c", linewidth=1.6, label=f"RUL 95 % Nouveau modèle = {rul_95_new:.0f} cyc")
    ax2.axvline(rul_true, color="black", linewidth=2.0, label=f"Vraie RUL réelle = {rul_true:.0f} cyc")
    ax2.set_xlim(300, 520)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Cycles futurs Δe à partir d'aujourd'hui")
    ax2.set_ylabel("Probabilité de survie S(Δe) (%)")
    ax2.set_title(r"2. Courbe de survie $S(\Delta e)$ : Gaussienne du début vs Nouveau", fontweight="bold")
    ax2.legend(fontsize=7.9, loc="lower left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "19_comparaison_gaussienne_initiale_vs_nouveau.png", bbox_inches="tight")
    plt.close(fig)


def main():
    r_all = load_enriched_cv_residuals()

    # 1. Fit avec filtre causal d'origine (soh_last_cu > 80 %)
    r_causal = r_all[r_all["soh_last_cu"] > 80.0].reset_index(drop=True)
    sp_causal = fit_sigma_cu_horizon(r_causal)
    sig_c = sp_causal["a"] + sp_causal["b1_cu_age"] * r_causal["cu_age"].to_numpy(float) + sp_causal["b2_delta_e"] * r_causal["h"].to_numpy(float)
    lp_causal = fit_choice_a_laws(r_causal["err"].to_numpy(float) / sig_c)
    diag_causal = plot_histogram_and_qq(
        r_causal,
        sp_causal,
        lp_causal,
        f"LightGBM soh_hybrid — Filtre causal soh_last_cu > 80 % ({len(r_causal):,} / {len(r_all):,} paires)",
        FIG_DIR / "16_choix_A_histogram_qq_causal_cu80.png",
    )

    # 2. Fit sans aucun filtre (100 % des 2 131 430 paires)
    sp_all = fit_sigma_cu_horizon(r_all)
    sig_a = sp_all["a"] + sp_all["b1_cu_age"] * r_all["cu_age"].to_numpy(float) + sp_all["b2_delta_e"] * r_all["h"].to_numpy(float)
    lp_all = fit_choice_a_laws(r_all["err"].to_numpy(float) / sig_a)
    diag_all = plot_histogram_and_qq(
        r_all,
        sp_all,
        lp_all,
        f"LightGBM soh_hybrid — SANS AUCUN FILTRE ({len(r_all):,} / {len(r_all):,} paires, 100 %)",
        FIG_DIR / "17_choix_A_histogram_qq_no_filter.png",
    )

    # 3. Figures d'application Go/No-Go et comparaison Gaussienne initiale
    plot_case_studies(sp_all, lp_all)

    # 4. Évaluation hors-échantillon sur les 378 landmarks RUL
    lm_summary = evaluate_landmarks_oof(r_all)
    if not lm_summary.empty:
        print("=== Benchmark RUL hors-échantillon (378 landmarks sur 126 cellules) ===")
        print(lm_summary.to_string(index=False))

    out_payload = {
        "causal_origin_soh_last_cu_gt_80": {
            "sigma": sp_causal,
            "laws": lp_causal,
            "diagnostics": diag_causal,
        },
        "unfiltered_all_pairs": {
            "sigma": sp_all,
            "laws": lp_all,
            "diagnostics": diag_all,
        },
        "landmark_oof_benchmark": lm_summary.to_dict(orient="records") if not lm_summary.empty else [],
    }
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "residual_choice_a_params.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved parameters & diagnostics -> {EXP / 'residual_choice_a_params.json'}")


if __name__ == "__main__":
    main()
