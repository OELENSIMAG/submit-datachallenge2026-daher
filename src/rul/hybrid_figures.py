"""Figures of the hybrid RUL study -> docs/figures_rul_hybrid/"""
import numpy as np
from scipy import stats

from .hybrid import GRID, SOH_EOL, binned, brownian_paths, fit_sigma, sigma_brown, sigma_lin
from .run_rul import AQUA, AXIS, BLUE, GRID as GRIDCOL, INK, INK2, ORANGE, ROOT, YELLOW, plt

FIG = ROOT / "docs/figures_rul_hybrid"
NAMES = {"A_original": "Wiener, original script", "C_bayes_cu": "Wiener, drift per cell (C)",
         "H0_lgbm_point": "LightGBM forecast only (no interval)",
         "H1_note_linear_sigma": "Note: Φ, σ = a + bΔe",
         "H2_note_brownian_sigma": "Note: Φ, Brownian σ",
         "H3_brownian_paths": "LightGBM + Brownian paths",
         "H4_brownian_sigma_empirical_tails": "Brownian σ + real error tails"}
COL = {"A_original": AXIS, "C_bayes_cu": YELLOW, "H0_lgbm_point": INK2, "H1_note_linear_sigma": AQUA,
       "H2_note_brownian_sigma": BLUE, "H3_brownian_paths": "#1757ac", "H4_brownian_sigma_empirical_tails": ORANGE}
LCOL = {95.0: BLUE, 90.0: ORANGE, 85.0: AQUA}
LMARK = {95.0: "o", 90.0: "s", 85.0: "^"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def fig_sigma(res):
    g = binned(res)
    p = fit_sigma(res)
    h = np.geomspace(5, 5000, 300)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(g.h, np.sqrt(g.ms), linestyle="none", marker="o", markersize=7, color=INK,
            label="Observed error spread (RMS, cross-validation)")
    ax.plot(h, sigma_brown(p, h), color=BLUE,
            label=f"Brownian fit: σ² = {p['s0_2']:.2f} + {p['w']:.4f}·Δe" + (" (κ = 0)" if p["kappa"] == 0 else f" + {p['kappa']:.1e}·Δe²"))
    ax.plot(h, sigma_lin(p, h), color=AQUA, linestyle="--", label=f"Note: σ = {p['a']:.2f} + {p['b']:.4f}·Δe")
    ax.set_xscale("log")
    ax.set_xlabel("Horizon Δe (EFC ahead)")
    ax.set_ylabel("σ(Δe), SoH points")
    ax.set_title("How the forecast error grows with the horizon", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    ax.axhline(0, color=INK2, linewidth=1, linestyle="--")
    ax.plot(g.h, g["mean"], marker="o", markersize=7, color=ORANGE, label="Mean error (truth − forecast)")
    ax.set_xscale("log")
    ax.set_xlabel("Horizon Δe (EFC ahead)")
    ax.set_ylabel("SoH points")
    ax.set_title("Is the forecast unbiased? (note's assumption: mean 0)", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, "01_sigma_vs_horizon.png")


def fig_example(cells, curves, pairs, fold, params):
    r = pairs[pairs.landmark == 90.0].copy()
    r = r.iloc[(r.rul_true - r.rul_true.median()).abs().argsort()[:1]]
    row = r.iloc[0]
    c = cells[int(row.i)]
    p = params[int(fold[int(row.i)])]
    s_hat = curves[f"{c['cell']}|90.0"]
    t0 = curves[f"{c['cell']}|90.0|origin"][0]
    sig = sigma_brown(p, GRID)
    _, first = brownian_paths(s_hat, p, n=2000, seed=1)
    keep = GRID <= max(row.rul_true * 2.2, 400)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1.5, 1]))
    ax = axes[0]
    rng = np.random.default_rng(3)
    step = np.diff(np.r_[0.0, GRID])
    for j in range(25):
        noise = (np.sqrt(p["s0_2"]) * rng.normal() + np.sqrt(p["w"]) * np.cumsum(rng.normal(size=len(GRID)) * np.sqrt(step))
                 + np.sqrt(p["kappa"]) * GRID * rng.normal())
        ax.plot(GRID[keep], (s_hat + noise)[keep], color=BLUE, linewidth=0.6, alpha=0.35,
                label="Brownian paths around the forecast" if j == 0 else None)
    ax.fill_between(GRID[keep], (s_hat - 1.645 * sig)[keep], (s_hat + 1.645 * sig)[keep], color=BLUE, alpha=0.12,
                    linewidth=0, label="90 % band  ŝ ± 1.645 σ(Δe)")
    ax.plot(GRID[keep], s_hat[keep], color=BLUE, linewidth=2.2, label="LightGBM forecast ŝ(Δe)")
    after = (c["efc"] >= t0) & (c["efc"] - t0 <= GRID[keep][-1])
    ax.plot(c["efc"][after] - t0, c["soh"][after], color=INK, linewidth=2, label="True SoH")
    ax.axhline(SOH_EOL, color=INK, linestyle="--", linewidth=1)
    ax.axvline(row.rul_true, color=INK, linestyle=":", linewidth=1.5)
    ax.set_ylabel("SoH (%)")
    ax.set_ylim(SOH_EOL - 12, 92)
    ax.set_title(f"Cell {c['cell'][5:11]}, forecast made at SoH 90 %", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    S_note = np.minimum.accumulate(stats.norm.cdf((s_hat - SOH_EOL) / sig))
    S_path = 1 - np.searchsorted(np.sort(first), GRID, side="right") / len(first)
    ax.plot(GRID[keep], S_note[keep], color=AQUA, label="Note: S(Δe) = Φ((ŝ − 80)/σ)")
    ax.plot(GRID[keep], S_path[keep], color="#1757ac", linestyle="--", label="Brownian paths: P(never below 80 before Δe)")
    ax.axvline(row.rul_true, color=INK, linestyle=":", linewidth=1.5, label=f"True RUL: {row.rul_true:.0f} EFC")
    for lvl in (0.95, 0.5, 0.05):
        ax.axhline(lvl, color=AXIS, linewidth=0.8)
    ax.set_xlabel("Δe: cycles after the forecast (EFC)")
    ax.set_ylabel("S(Δe) = P(RUL > Δe)")
    ax.set_title("Survival curve: probability the battery is still above 80 %", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "02_example_forecast_and_survival.png")


def fig_metrics(summ):
    s = summ[summ.landmark == "all"].set_index("variant").reindex(list(NAMES))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    y = np.arange(len(s))[::-1]
    for ax, col, title, ref in [(axes[0], "median_ae", "Typical error, EFC (lower is better)", None),
                                (axes[1], "coverage_90", "90 % interval coverage (target 0.90)", 0.9),
                                (axes[2], "bias_ratio", "Bias: predicted / true (1 = unbiased)", 1.0)]:
        vals = s[col].to_numpy()
        ax.barh(y, np.nan_to_num(vals), color=[COL[v] for v in s.index], height=0.6)
        for yi, v in zip(y, vals):
            ax.text((0 if np.isnan(v) else v) + 0.01 * np.nanmax(vals), yi,
                    "n/a" if np.isnan(v) else (f"{v:.0f}" if col == "median_ae" else f"{v:.2f}"),
                    va="center", color=INK, fontsize=8)
        if ref:
            ax.axvline(ref, color=INK, linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [NAMES[v] for v in s.index], fontsize=8)
    fig.suptitle("RUL to SoH 80 % on 378 forecasts (126 cells, never seen in training)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "03_metrics.png")


def fig_scatter(allres):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
    for ax, v in zip(axes, ["C_bayes_cu", "H0_lgbm_point", "H3_brownian_paths"]):
        g = allres[allres.variant == v]
        for L in (95.0, 90.0, 85.0):
            s = g[g.landmark == L]
            ax.plot(s.rul_true, np.maximum(s["median"], 5), linestyle="none", marker=LMARK[L], markersize=4,
                    color=LCOL[L], alpha=0.8, label=f"From SoH {L:.0f} %")
        ax.plot([5, 6000], [5, 6000], color=INK2, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(5, 6000)
        ax.set_ylim(5, 6000)
        ax.set_title(NAMES[v], fontsize=10)
        ax.set_xlabel("True RUL (EFC)")
    axes[0].set_ylabel("Predicted RUL, median (EFC)")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "04_predicted_vs_true.png")


def make_all(res, params, allres, summ, cells, curves, pairs, fold):
    fig_sigma(res)
    fig_example(cells, curves, pairs, fold, params)
    fig_metrics(summ)
    fig_scatter(allres)
