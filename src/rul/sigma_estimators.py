"""Four estimators of the note's linear error model e ~ N(0, (a + b De)^2), no Brownian motion.

Data: cross-validation errors e = SoH_true - forecast at horizon De (experiments/rul_hybrid/
cv_residuals.parquet, written by `python -m src.rul.hybrid predict`). Every cell has the same
total weight (each pair weighs 1 / number of pairs of its cell), like the challenge score.

  1  moments on bins      : least squares of a + b De on the per-bin RMS error
  2  |error| regression   : E|e| = sigma sqrt(2/pi)  ->  weighted LS of sqrt(pi/2)|e| on De (closed form)
  3  maximum likelihood   : maximise sum w [-log(a + b De) - e^2 / (2 (a + b De)^2)]
  4  quantile regression  : 90 % quantile of |e| = c + d De (pinball loss), sigma = q90 / 1.645
Also: coverage of +-1.645 sigma, cell-bootstrap interval of estimator 2, tail heaviness.
From the repo root: python -m src.rul.sigma_estimators   (also draws figures 05 and 06)
"""
import json

import numpy as np
import pandas as pd
from scipy import optimize

from .hybrid import EXP, fit_sigma

Z90 = 1.6448536269514722


def fit_linear(r):
    """The four estimators of sigma = a + b De on a residual table (cell, h, err)."""
    w = (1.0 / r.groupby("cell").err.transform("size")).to_numpy()
    w = w / w.sum()
    h, e = r.h.to_numpy(), r.err.to_numpy()
    out = {}
    p = fit_sigma(r)
    out["1_moments_on_bins"] = (p["a"], p["b"])
    y = np.sqrt(np.pi / 2) * np.abs(e)
    X = np.column_stack([np.ones_like(h), h])
    out["2_abs_error_regression"] = tuple(np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y)))

    def nll(t):
        s_ = np.exp(t[0]) + np.exp(t[1]) * h
        return np.sum(w * (np.log(s_) + 0.5 * (e / s_) ** 2))
    t = optimize.minimize(nll, np.log([2.5, 0.004]), method="Nelder-Mead").x
    out["3_maximum_likelihood"] = tuple(np.exp(t))

    def pinball(t):
        u = np.abs(e) - (t[0] + t[1] * h)
        return np.sum(w * np.maximum(0.9 * u, -0.1 * u))
    t = optimize.minimize(pinball, [4.0, 0.006], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000)).x
    out["4_quantile_regression"] = (t[0] / Z90, t[1] / Z90)
    rows = []
    for name, (a, b) in out.items():
        rows.append(dict(method=name, a=a, b=b,
                         coverage_pm1645sigma=float(np.sum(w * (np.abs(e) <= Z90 * (a + b * h)))),
                         sigma_at_100=a + 100 * b, sigma_at_1000=a + 1000 * b))
    return pd.DataFrame(rows)


def with_target_soh(r):
    """Add origin/target EFC and the true SoH at the target (rows are in predict_stage order)."""
    from .wiener import read_train
    d = read_train()
    eo, et, st = [], [], []
    for c, _ in r.groupby("cell", sort=False):
        x = d[d.cell_id == c].sort_values("EFC")
        efc, soh = x.EFC.to_numpy(), x.soh_pct.to_numpy()
        for o in range(0, len(efc), 8):
            t = np.arange(o + 8, len(efc), 8)
            t = t[efc[t] > efc[o]]
            eo += [efc[o]] * len(t)
            et += list(efc[t])
            st += list(soh[t])
    r = r.assign(efc_origin=eo, efc_target=et, soh_target=st)
    assert np.allclose(r.efc_target - r.efc_origin, r.h)
    return r


def main():
    r = pd.read_parquet(EXP / "cv_residuals.parquet")
    r["w"] = 1.0 / r.groupby("cell").err.transform("size")
    h, e = r.h.to_numpy(), r.err.to_numpy()
    w = r.w.to_numpy() / r.w.sum()
    out = {}
    p = fit_sigma(r)
    out["1_moments_on_bins"] = (p["a"], p["b"])
    y = np.sqrt(np.pi / 2) * np.abs(e)
    X = np.column_stack([np.ones_like(h), h])
    out["2_abs_error_regression"] = tuple(np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y)))

    def nll(t):
        s = np.exp(t[0]) + np.exp(t[1]) * h
        return np.sum(w * (np.log(s) + 0.5 * (e / s) ** 2))
    t = optimize.minimize(nll, np.log([2.5, 0.004]), method="Nelder-Mead").x
    out["3_maximum_likelihood"] = tuple(np.exp(t))

    def pinball(t):
        u = np.abs(e) - (t[0] + t[1] * h)
        return np.sum(w * np.maximum(0.9 * u, -0.1 * u))
    t = optimize.minimize(pinball, [4.0, 0.006], method="Nelder-Mead",
                          options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000)).x
    out["4_quantile_regression"] = (t[0] / Z90, t[1] / Z90)

    rows = []
    for name, (a, b) in out.items():
        cover = float(np.sum(w * (np.abs(e) <= Z90 * (a + b * h))))
        rows.append(dict(method=name, a=a, b=b, coverage_pm1645sigma=cover,
                         sigma_at_100=a + 100 * b, sigma_at_1000=a + 1000 * b))
    table = pd.DataFrame(rows)

    # cell bootstrap of estimator 2 (sufficient statistics per cell -> fast)
    r["y"] = y
    for col, val in {"x0": r.w, "x1": r.w * r.h, "x2": r.w * r.h ** 2, "y0": r.w * r.y, "y1": r.w * r.h * r.y}.items():
        r[col] = val
    S = r.groupby("cell")[["x0", "x1", "x2", "y0", "y1"]].sum().to_numpy()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        s = S[rng.integers(0, len(S), len(S))].sum(0)
        boot.append(np.linalg.solve([[s[0], s[1]], [s[1], s[2]]], [s[3], s[4]]))
    boot = np.array(boot)
    ci = dict(a=np.percentile(boot[:, 0], [5, 95]).tolist(), b=np.percentile(boot[:, 1], [5, 95]).tolist())

    tails = []
    for lo, hi in [(0, 50), (50, 300), (300, 1000), (1000, 6000)]:
        g = r[(r.h > lo) & (r.h <= hi)].err
        tails.append(dict(horizon=f"{lo}-{hi}", mean_abs=g.abs().mean(), rms=np.sqrt((g ** 2).mean()),
                          ratio=np.sqrt((g ** 2).mean()) / g.abs().mean()))
    pd.set_option("display.width", 200)
    print(table.round(5).to_string(index=False))
    print("estimator 2, 90 % cell-bootstrap:", {k: [round(x, 5) for x in v] for k, v in ci.items()})
    print(pd.DataFrame(tails).round(2).to_string(index=False), "\n(Gaussian ratio RMS / mean|e| = 1.25)")
    (EXP / "sigma_linear_estimators.json").write_text(json.dumps(
        dict(estimators=table.to_dict("records"), bootstrap_estimator_2=ci, tails=pd.DataFrame(tails).to_dict("records")),
        indent=1, default=float))


# ---------------------------------------------------------------- figures
def weighted_quantiles(x, w, probs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw = (cw - 0.5 * w[o]) / cw[-1]
    return np.interp(probs, cw, x[o])


def figures():
    """05: histogram of standardised errors (log scale) + QQ plot for the 4 estimators.
    06: raw errors by horizon group, histogram vs Gaussian with the same RMS + QQ plot."""
    from scipy import stats
    from .hybrid_figures import FIG, save
    from .run_rul import AQUA, AXIS, BLUE, INK, INK2, ORANGE, YELLOW, plt
    r = pd.read_parquet(EXP / "cv_residuals.parquet")
    w = (1.0 / r.groupby("cell").err.transform("size")).to_numpy()
    h, e = r.h.to_numpy(), r.err.to_numpy()
    est = json.loads((EXP / "sigma_linear_estimators.json").read_text())["estimators"]
    cols = {"1_moments_on_bins": YELLOW, "2_abs_error_regression": AQUA, "3_maximum_likelihood": ORANGE,
            "4_quantile_regression": BLUE}
    labels = {"1_moments_on_bins": "1. moments on bins", "2_abs_error_regression": "2. regression of |e|",
              "3_maximum_likelihood": "3. maximum likelihood", "4_quantile_regression": "4. quantile regression"}
    probs = np.r_[np.geomspace(1e-5, 0.01, 60), np.linspace(0.01, 0.99, 200)[1:-1], 1 - np.geomspace(0.01, 1e-5, 60)]
    theo = stats.norm.ppf(probs)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    best = next(x for x in est if x["method"] == "4_quantile_regression")
    z = e / (best["a"] + best["b"] * h)
    bins = np.linspace(-12, 12, 121)
    dens, _ = np.histogram(z, bins=bins, weights=w / w.sum(), density=True)
    ax.bar(bins[:-1], dens, width=np.diff(bins), align="edge", color=AXIS, edgecolor="white", linewidth=0.3,
           label="Standardised errors z = e / σ(Δe), estimator 4")
    g = np.linspace(-12, 12, 400)
    ax.plot(g, stats.norm.pdf(g), color=BLUE, label="N(0, 1): the note's assumption")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("z")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Histogram: peaked centre, heavy tails", fontsize=10)
    ax.text(12.5, 0.5, f"beyond ±4: {np.sum(w * (np.abs(z) > 4)) / w.sum():.2%} of errors\n(Gaussian: 0.006 %)",
            ha="right", va="top", color=INK2, fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    ax = axes[1]
    for x in est:
        zq = weighted_quantiles(e / (x["a"] + x["b"] * h), w, probs)
        ax.plot(theo, zq, color=cols[x["method"]], linewidth=1.8, label=labels[x["method"]])
    ax.plot([-4.5, 4.5], [-4.5, 4.5], color=INK, linestyle="--", linewidth=1, label="Perfect Gaussian fit")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("N(0, 1) quantile")
    ax.set_ylabel("Quantile of e / σ(Δe)")
    ax.set_title("QQ plot of the standardised errors, 4 estimators", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    fig.suptitle("Is the note's assumption e ~ N(0, (a + bΔe)²) true? (cross-validation errors, cells weighted equally)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "05_errors_histogram_qq.png")

    groups = [(0, 50, BLUE), (50, 300, AQUA), (300, 1000, YELLOW), (1000, 6000, ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for lo, hi, col in groups:
        m = (h > lo) & (h <= hi)
        ee, ww = e[m], w[m]
        rms = np.sqrt(np.sum(ww * ee ** 2) / ww.sum())
        bins = np.linspace(-30, 30, 121)
        dens, _ = np.histogram(ee, bins=bins, weights=ww / ww.sum(), density=True)
        mid = 0.5 * (bins[1:] + bins[:-1])
        axes[0].plot(mid, np.where(dens > 0, dens, np.nan), color=col, linewidth=1.6,
                     label=f"Δe {lo}–{hi} EFC (RMS {rms:.1f} pts)")
        axes[0].plot(mid, stats.norm.pdf(mid, 0, rms), color=col, linewidth=1, linestyle=":")
        zq = weighted_quantiles(ee / rms, ww, probs)
        axes[1].plot(theo, zq, color=col, linewidth=1.8, label=f"Δe {lo}–{hi} EFC")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-6, 1)
    axes[0].set_xlabel("Error e = true SoH − forecast (SoH points)")
    axes[0].set_ylabel("Density (log scale)")
    axes[0].set_title("Histogram by horizon (dotted: Gaussian with the same RMS)", fontsize=10)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    axes[1].plot([-4.5, 4.5], [-4.5, 4.5], color=INK, linestyle="--", linewidth=1, label="Gaussian")
    axes[1].set_xlim(-4.5, 4.5)
    axes[1].set_ylim(-10, 10)
    axes[1].set_xlabel("N(0, 1) quantile")
    axes[1].set_ylabel("Quantile of e / RMS")
    axes[1].set_title("QQ plot by horizon", fontsize=10)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    fig.suptitle("Forecast errors by horizon: wider far ahead, never Gaussian",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "06_errors_by_horizon_histogram_qq.png")


def figure_soh_above_80(min_efc=None, fname="09_errors_histogram_qq_soh_above_80.png",
                        json_name="sigma_linear_estimators_soh_above_80.json", max_soh=None, min_soh=80.0):
    """Figure 09 (10): histogram + QQ of the standardised errors (linear sigma, no process model),
    only for targets whose true SoH is above 80 % (and, if min_efc is given, target EFC > min_efc)."""
    from scipy import stats
    from .hybrid_figures import save
    from .run_rul import AQUA, AXIS, BLUE, INK, INK2, ORANGE, YELLOW, plt
    r = with_target_soh(pd.read_parquet(EXP / "cv_residuals.parquet"))
    keep = r.soh_target > min_soh
    if min_efc is not None:
        keep &= r.efc_target > min_efc
    if max_soh is not None:
        keep &= r.soh_target < max_soh
    sub = r[keep].reset_index(drop=True)
    cond = (f"{min_soh:g} % < true SoH < {max_soh:g} %" if max_soh is not None else f"true SoH > {min_soh:g} %") + \
        (f" and target EFC > {min_efc}" if min_efc is not None else "")
    table = fit_linear(sub)
    w = (1.0 / sub.groupby("cell").err.transform("size")).to_numpy()
    h, e = sub.h.to_numpy(), sub.err.to_numpy()
    cols = {"1_moments_on_bins": YELLOW, "2_abs_error_regression": AQUA, "3_maximum_likelihood": ORANGE,
            "4_quantile_regression": BLUE}
    labels = {"1_moments_on_bins": "1. moments on bins", "2_abs_error_regression": "2. regression of |e|",
              "3_maximum_likelihood": "3. maximum likelihood", "4_quantile_regression": "4. quantile regression"}
    probs = np.r_[np.geomspace(1e-5, 0.01, 60), np.linspace(0.01, 0.99, 200)[1:-1], 1 - np.geomspace(0.01, 1e-5, 60)]
    theo = stats.norm.ppf(probs)
    best = table.set_index("method").loc["4_quantile_regression"]
    z = e / (best.a + best.b * h)
    beyond4 = float(np.sum(w * (np.abs(z) > 4)) / w.sum())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(wspace=0.3))
    ax = axes[0]
    bins = np.linspace(-12, 12, 121)
    dens, _ = np.histogram(z, bins=bins, weights=w / w.sum(), density=True)
    ax.bar(bins[:-1], dens, width=np.diff(bins), align="edge", color=AXIS, edgecolor="white", linewidth=0.3,
           label="Standardised errors z = e / σ(Δe), estimator 4")
    g = np.linspace(-12, 12, 400)
    ax.plot(g, stats.norm.pdf(g), color=BLUE, label="N(0, 1): the note's assumption")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("z")
    ax.set_ylabel("Density (log scale)")
    sign = "+" if best.b >= 0 else "−"
    ax.set_title(f"Histogram, σ = {best.a:.2f} {sign} {abs(best.b):.5f}·Δe\n"
                 f"{best.coverage_pm1645sigma:.1%} inside ±1.645, {beyond4:.2%} beyond ±4", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    ax = axes[1]
    for x in table.itertuples():
        ax.plot(theo, weighted_quantiles(e / (x.a + x.b * h), w, probs), color=cols[x.method], linewidth=1.8,
                label=labels[x.method])
    ax.plot([-4.5, 4.5], [-4.5, 4.5], color=INK, linestyle="--", linewidth=1, label="Perfect Gaussian fit")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("N(0, 1) quantile")
    ax.set_ylabel("Quantile of e / σ(Δe)")
    ax.set_title(f"QQ plot, 4 estimators refitted on {cond}", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
    fig.suptitle(f"Errors of forecasts with {cond} ({len(sub):,} of {len(r):,} pairs, "
                 f"{sub.cell.nunique()} cells), linear σ, no process model",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, fname)
    tails = []
    for lo, hi in [(0, 50), (50, 300), (300, 1000), (1000, 6000)]:
        m = (sub.h > lo) & (sub.h <= hi)
        g_ = sub[m].err
        if len(g_):
            tails.append(dict(horizon=f"{lo}-{hi}", pairs=int(m.sum()), mean_abs=g_.abs().mean(),
                              rms=np.sqrt((g_ ** 2).mean()), ratio=np.sqrt((g_ ** 2).mean()) / g_.abs().mean()))
    res = dict(pairs=int(len(sub)), cells=int(sub.cell.nunique()), beyond_4=beyond4,
               estimators=table.to_dict("records"), tails=tails)
    (EXP / json_name).write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(table.round(5).to_string(index=False))
    print(pd.DataFrame(tails).round(2).to_string(index=False))
    print("beyond +-4 (estimator 4):", round(beyond4, 4))


if __name__ == "__main__":
    main()
    figures()
    figure_soh_above_80()
    figure_soh_above_80(200, "10_errors_histogram_qq_soh_above_80_efc_above_200.png",
                        "sigma_linear_estimators_soh_above_80_efc_above_200.json")
    figure_soh_above_80(None, "11_errors_histogram_qq_soh_80_95.png", "sigma_linear_estimators_soh_80_95.json",
                        max_soh=95)
    figure_soh_above_80(None, "12_errors_histogram_qq_soh_80_90.png", "sigma_linear_estimators_soh_80_90.json",
                        max_soh=90)
    figure_soh_above_80(None, "13_errors_histogram_qq_soh_80_85.png", "sigma_linear_estimators_soh_80_85.json",
                        max_soh=85)
    figure_soh_above_80(None, "14_errors_histogram_qq_soh_80_81.png", "sigma_linear_estimators_soh_80_81.json",
                        max_soh=81)
    figure_soh_above_80(None, "15_errors_histogram_qq_soh_at_80.png", "sigma_linear_estimators_soh_at_80.json",
                        max_soh=80.25, min_soh=79.75)
