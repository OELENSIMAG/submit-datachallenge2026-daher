"""Does the forecast error behave like the Brownian model sigma^2 = s0^2 + w De + kappa De^2?

Two testable claims, checked on the cross-validation errors (cells weighted equally):
  marginal : e(De) ~ N(0, sigma_B^2(De))                     -> figure 07 (histogram + QQ)
  path     : for one forecast (fixed origin), the increments e(De_{j+1}) - e(De_j) are independent
             N(0, w (De_{j+1} - De_j))                       -> figure 08 (histogram, QQ, autocorrelation)
The path claim is what the first-passage simulation (variant H3) relies on.
From the repo root: python -m src.rul.brownian_checks
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from .hybrid import EXP, fit_sigma, sigma_brown
from .sigma_estimators import weighted_quantiles


def increments(r, p):
    """Standardised increments along each forecast path (one path = one cell, one origin)."""
    h, e, cell = r.h.to_numpy(), r.err.to_numpy(), r.cell.to_numpy()
    w = (1.0 / r.groupby("cell").err.transform("size")).to_numpy()
    new = np.r_[True, (cell[1:] != cell[:-1]) | (np.diff(h) <= 0)]  # rows are grouped by origin, h increasing
    path = np.cumsum(new)
    same = ~new[1:]
    z = np.diff(e)[same] / np.sqrt(p["w"] * np.diff(h)[same])
    return z, w[1:][same], path[1:][same]


def acf(z, path, lags=range(1, 11)):
    out = []
    for k in lags:
        ok = path[k:] == path[:-k]
        out.append(np.corrcoef(z[:-k][ok], z[k:][ok])[0, 1])
    return np.array(out)


def main():
    from .hybrid_figures import save
    from .run_rul import AXIS, BLUE, INK, INK2, ORANGE, YELLOW, plt
    r = pd.read_parquet(EXP / "cv_residuals.parquet")
    p = fit_sigma(r)
    w = (1.0 / r.groupby("cell").err.transform("size")).to_numpy()
    h, e = r.h.to_numpy(), r.err.to_numpy()
    zb = e / sigma_brown(p, h)
    lin = {x["method"]: x for x in json.loads((EXP / "sigma_linear_estimators.json").read_text())["estimators"]}
    probs = np.r_[np.geomspace(1e-5, 0.01, 60), np.linspace(0.01, 0.99, 200)[1:-1], 1 - np.geomspace(0.01, 1e-5, 60)]
    theo = stats.norm.ppf(probs)
    share = lambda m, ww: float(np.sum(ww * m) / ww.sum())  # noqa: E731
    res = dict(sigma=dict(p), marginal_coverage_1645=share(np.abs(zb) <= 1.645, w),
               marginal_beyond_4=share(np.abs(zb) > 4, w))

    # ---- figure 07: marginal claim
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(wspace=0.3))
    ax = axes[0]
    bins = np.linspace(-12, 12, 121)
    dens, _ = np.histogram(zb, bins=bins, weights=w / w.sum(), density=True)
    ax.bar(bins[:-1], dens, width=np.diff(bins), align="edge", color=AXIS, edgecolor="white", linewidth=0.3,
           label="Standardised errors z = e / σ_B(Δe)")
    g = np.linspace(-12, 12, 400)
    ax.plot(g, stats.norm.pdf(g), color=BLUE, label="N(0, 1): Brownian model")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("z")
    ax.set_ylabel("Density (log scale)")
    ax.set_title(f"Histogram, σ_B² = {p['s0_2']:.2f} + {p['w']:.4f}·Δe\n"
                 f"{res['marginal_coverage_1645']:.1%} inside ±1.645 (target 90 %), "
                 f"{res['marginal_beyond_4']:.1%} beyond ±4", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    ax = axes[1]
    for z, col, lab in [(zb, BLUE, "Brownian σ_B(Δe)"),
                        (e / (lin["1_moments_on_bins"]["a"] + lin["1_moments_on_bins"]["b"] * h), YELLOW, "linear σ, estimator 1"),
                        (e / (lin["4_quantile_regression"]["a"] + lin["4_quantile_regression"]["b"] * h), ORANGE, "linear σ, estimator 4")]:
        ax.plot(theo, weighted_quantiles(z, w, probs), color=col, linewidth=1.8, label=lab)
    ax.plot([-4.5, 4.5], [-4.5, 4.5], color=INK, linestyle="--", linewidth=1, label="Perfect Gaussian fit")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("N(0, 1) quantile")
    ax.set_ylabel("Quantile of e / σ(Δe)")
    ax.set_title("QQ plot: Brownian vs linear σ", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    fig.suptitle("Brownian model, marginal claim: e(Δe) ~ N(0, σ_B²(Δe))?",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "07_brownian_marginal_histogram_qq.png")

    # ---- figure 08: path claim (independent Gaussian increments)
    zi, wi, path = increments(r, p)
    ac = acf(zi, path)
    res.update(increments=int(len(zi)), increment_rms=float(np.sqrt(np.sum(wi * zi ** 2) / wi.sum())),
               increment_near_zero=share(np.abs(zi) < 0.1, wi), increment_beyond_4=share(np.abs(zi) > 4, wi),
               autocorrelation_lags_1_10=ac.tolist())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    bins = np.linspace(-15, 15, 151)
    dens, _ = np.histogram(zi, bins=bins, weights=wi / wi.sum(), density=True)
    ax.bar(bins[:-1], dens, width=np.diff(bins), align="edge", color=AXIS, edgecolor="white", linewidth=0.3,
           label="Standardised increments  Δe / √(w·dΔe)")
    g = np.linspace(-15, 15, 400)
    ax.plot(g, stats.norm.pdf(g), color=BLUE, label="N(0, 1): Brownian increments")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 5)
    ax.set_xlabel("Standardised increment")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Histogram of the increments", fontsize=10)
    ax.text(15, 2, f"|z| < 0.1: {res['increment_near_zero']:.0%}\nbeyond ±4: {res['increment_beyond_4']:.1%}",
            ha="right", va="top", color=INK2, fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    ax = axes[1]
    ax.plot(theo, weighted_quantiles(zi, wi, probs), color=BLUE, linewidth=1.8, label="Increments")
    ax.plot([-4.5, 4.5], [-4.5, 4.5], color=INK, linestyle="--", linewidth=1, label="Brownian (Gaussian)")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-15, 15)
    ax.set_xlabel("N(0, 1) quantile")
    ax.set_ylabel("Quantile of the standardised increment")
    ax.set_title("QQ plot of the increments", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    ax = axes[2]
    lags = np.arange(1, 11)
    ax.bar(lags, ac, color=BLUE, width=0.6, label="Observed")
    for k, v in zip(lags, ac):
        ax.text(k, v + 0.015, f"{v:.2f}", ha="center", color=INK, fontsize=8)
    ax.axhline(0, color=INK, linestyle="--", linewidth=1, label="Brownian: 0")
    ax.set_xticks(lags)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Lag (steps of ≈ 8 EFC along the same forecast)")
    ax.set_ylabel("Autocorrelation of increments")
    ax.set_title("Are successive increments independent?", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.suptitle("Brownian model, path claim: independent Gaussian increments along a forecast?",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "08_brownian_increments_histogram_qq_acf.png")

    (EXP / "brownian_checks.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
