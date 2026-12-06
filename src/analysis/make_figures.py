"""Figures for the soh_hybrid write-up -> docs/figures/*.png

Usage (repo root):
    python -m src.analysis.make_figures [--holdout-model DIR --holdout-cells cells.txt]
The forecast figures need a model trained WITHOUT the plotted cells (e.g. trained with
`python -m src.soh_hybrid.train --exclude cells.txt --out DIR`); they are skipped otherwise.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .evt_analysis import EOL, intervals, read_train, weibull_fit  # noqa: E402
from .evt_validation import fit_gpd, km  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/soh_hybrid/results"
OUT = ROOT / "docs/figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RNG = np.random.default_rng(2)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.labelcolor": INK2, "lines.linewidth": 2,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- model results
def fig_model_comparison():
    rows = [("Mean-rate baseline", 26.49), ("Hold last check-up", 11.07),
            ("GRU baseline (retrained)", 4.70), ("soh_hybrid v1", 2.81),
            ("+ tuning", 2.69), ("+ feature selection", 2.64)]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(rows))[::-1]
    colors = [AXIS] * 3 + [BLUE] * 3
    ax.barh(y, [v for _, v in rows], color=colors, height=0.6)
    for yi, (_, v) in zip(y, rows):
        ax.text(v + 0.3, yi, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.set_xlabel("Macro-cell MAE, SoH points (lower is better)")
    ax.set_title("Forecast error, 5-fold cross-validation by cell")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 29)
    save(fig, "01_model_comparison.png")


def fig_selection_path():
    path = [("All 14 groups", 2.735), ("− whole-life usage", 2.663), ("− √ horizon", 2.638),
            ("− impedance", 2.642), ("− √ (SEI)", 2.635)]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    x = np.arange(len(path))
    ax.plot(x, [v for _, v in path], color=BLUE, marker="o", markersize=7)
    for xi, (_, v) in zip(x, path):
        ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [n for n, _ in path], fontsize=9)
    ax.set_ylabel("Macro MAE (pts)")
    ax.set_ylim(2.6, 2.77)
    ax.set_title("Backward elimination of feature groups")
    save(fig, "02_feature_selection.png")


def fig_grid():
    leaves, mins = [15, 31, 63], [5, 10, 20, 40]
    v = np.array([[2.648, 2.655, 2.652, 2.659], [2.644, 2.640, 2.637, 2.639],
                  [2.665, 2.651, 2.638, 2.643]])
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#1757ac", "#84b9f3", "#e8f1fc"])
    im = ax.imshow(v, cmap=cmap, aspect="auto")
    for i in range(3):
        for j in range(4):
            best = (i, j) == (1, 2)
            ax.text(j, i, f"{v[i, j]:.3f}" + ("\nchosen" if best else ""), ha="center", va="center",
                    fontsize=9, color="#ffffff" if v[i, j] < 2.642 else INK,
                    fontweight="bold" if best else "normal")
    ax.set_xticks(range(4), mins)
    ax.set_yticks(range(3), leaves)
    ax.set_xlabel("Minimum samples per leaf")
    ax.set_ylabel("Leaves per tree")
    ax.grid(False)
    ax.set_title("Grid search: 12 settings × 5 folds × 3 seeds")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("Macro MAE (pts)", color=INK2)
    cb.outline.set_visible(False)
    save(fig, "09_grid_search.png")


def fig_forecasts(model_dir, cells_file, d):
    import sys
    sys.path.insert(0, str(ROOT))
    from src.soh_hybrid import features as F
    from src.soh_hybrid.model import Model
    m = Model.__new__(Model)
    _load_any(m, model_dir)
    held = cells_file.read_text().split()
    sub = d[d.cell_id.isin(held)].sort_values(["cell_id", "point_index"])
    # error by horizon, held-out cells, model vs holding the last check-up
    rec = []
    curves = {}
    for c, x in sub.groupby("cell_id"):
        X = F.to_matrix(x)
        efc, soh = x.EFC.to_numpy(), x.soh_pct.to_numpy()
        fc = []
        for o in range(0, len(x), 8):
            t = np.arange(o + 8, len(x), 8)
            t = t[efc[t] > efc[o]]
            if not t.size:
                continue
            p = m.predict(x.iloc[:o + 1], efc[t])
            anchor = X[o, F.I["soh_last_cu"]]
            for ti, pi in zip(t, p):
                rec.append((c, efc[ti] - efc[o], abs(pi - soh[ti]), abs(anchor - soh[ti])))
            fc.append((o, efc[t], p))
        curves[c] = (efc, soh, x.drop_duplicates("EFC_last_cu")[["EFC_last_cu", "soh_last_cu"]].to_numpy(), fc)
    r = pd.DataFrame(rec, columns=["cell", "h", "model", "hold"])
    bins = [0, 50, 100, 200, 400, 800, 1600, 5000]
    r["bin"] = pd.cut(r.h, bins)
    g = r.groupby(["bin", "cell"], observed=True)[["model", "hold"]].mean().groupby("bin", observed=True).mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    xs = np.arange(len(g))
    ax.plot(xs, g.hold, color=ORANGE, marker="s", markersize=7, linestyle="--", label="Hold last check-up")
    ax.plot(xs, g.model, color=BLUE, marker="o", markersize=7, label="soh_hybrid")
    ax.text(xs[-1] + 0.1, g.hold.iloc[-1], "Hold last check-up", color=INK2, va="center", fontsize=9)
    ax.text(xs[-1] + 0.1, g.model.iloc[-1], "soh_hybrid", color=INK2, va="center", fontsize=9)
    ax.set_xticks(xs, [f"{int(b.left)}–{int(b.right)}" for b in g.index], fontsize=8, rotation=25)
    ax.set_xlabel("Forecast horizon (EFC ahead)")
    ax.set_ylabel("MAE (SoH pts)")
    ax.set_xlim(-0.3, len(g) + 1.2)
    ax.set_title(f"Error grows with horizon ({r.cell.nunique()} held-out cells)")
    save(fig, "03_error_by_horizon.png")
    # example forecasts: best, median and worst held-out cells
    per = r.groupby("cell").model.mean().sort_values()
    picks = [per.index[0], per.index[len(per) // 2], per.index[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for ax, c, lab in zip(axes, picks, ["Best cell", "Median cell", "Worst cell"]):
        efc, soh, cu, fc = curves[c]
        ax.plot(efc, soh, color=INK2, linewidth=1.5, label="True SoH (interpolated)")
        ax.plot(cu[:, 0], cu[:, 1], linestyle="none", marker="o", markersize=6, color=INK,
                label="Check-ups")
        step = max(1, len(fc) // 5)
        for k, (o, te, p) in enumerate(fc[::step]):
            ax.plot(te, p, color=BLUE, linewidth=1.4, alpha=0.85,
                    label="Forecasts from 5 origins" if k == 0 else None)
            ax.plot(efc[o], soh[o], marker="|", color=BLUE, markersize=10)
        ax.set_title(f"{lab}: MAE {per[c]:.2f} pts")
        ax.set_xlabel("EFC")
    axes[0].set_ylabel("SoH (%)")
    axes[0].legend(loc="lower left", fontsize=8)
    save(fig, "04_forecast_examples.png")


RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # early -> late origin


def predict_cells(model_dir, cells_file, d, step=8):
    """Forecasts of a hold-out model on its held-out cells, from every origin."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.soh_hybrid.model import Model
    m = Model.__new__(Model)
    _load_any(m, model_dir)
    held = cells_file.read_text().split()
    out = {}
    for c, x in d[d.cell_id.isin(held)].sort_values(["cell_id", "point_index"]).groupby("cell_id"):
        efc, soh = x.EFC.to_numpy(), x.soh_pct.to_numpy()
        cu = x.drop_duplicates("EFC_last_cu")[["EFC_last_cu", "soh_last_cu"]].to_numpy()
        fc, err = [], []
        for o in range(0, len(x), step):
            t = np.arange(o + 8, len(x), 8)
            t = t[efc[t] > efc[o]]
            if t.size:
                p = m.predict(x.iloc[:o + 1], efc[t])
                fc.append((o, efc[t], p))
                err.append(np.abs(p - soh[t]))
        out[c] = dict(efc=efc, soh=soh, cu=cu, fc=fc, dom=x.domain_id.iloc[0][7:10],
                      mae=float(np.mean(np.concatenate(err))) if err else np.nan)
    return out


def draw_cell(ax, r, n_origins=5, legend=False, small=False):
    efc, soh, fc = r["efc"], r["soh"], r["fc"]
    ax.plot(efc, soh, color=INK, linewidth=1.2 if small else 1.8, label="True SoH (interpolated)", zorder=3)
    ax.plot(r["cu"][:, 0], r["cu"][:, 1], linestyle="none", marker="o", markersize=3 if small else 6,
            color=INK, label="Check-ups (measured)", zorder=4)
    picks = np.unique(np.linspace(0, len(fc) - 1, min(n_origins, len(fc))).astype(int))
    for j, i in enumerate(picks):
        o, te, p = fc[i]
        col = RAMP[int(round(j * (len(RAMP) - 1) / max(len(picks) - 1, 1)))] if len(picks) <= len(RAMP) \
            else matplotlib.colors.LinearSegmentedColormap.from_list("r", RAMP)(j / (len(picks) - 1))
        ax.plot(np.r_[efc[o], te], np.r_[soh[o], p], color=col, linewidth=1.1 if small else 1.8,
                label=f"Forecast from EFC {efc[o]:.0f}" if legend else None, zorder=2)
        ax.plot(efc[o], soh[o], marker="o", markersize=3 if small else 6, color=col,
                markeredgecolor="white", zorder=5)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)


def fig_predictions(res):
    """All held-out cells (small multiples) + one large figure per cell."""
    order = sorted(res, key=lambda c: res[c]["mae"])
    ncol = 6
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow))
    for ax, c in zip(axes.flat, order):
        draw_cell(ax, res[c], small=True)
        ax.set_title(f"{c[5:11]} ({res[c]['dom']}) · MAE {res[c]['mae']:.2f}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("SoH (%)", fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("EFC", fontsize=8)
    fig.suptitle(f"Forecasts on {len(order)} held-out cells (model never saw them), sorted from best "
                 "to worst. Black: true SoH and check-ups; blue: forecasts from 5 origins, "
                 "light = early, dark = late",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "10_predictions_all_heldout.png")
    sub = OUT / "predictions"
    for k, c in enumerate(order):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        draw_cell(ax, res[c], n_origins=5, legend=True)
        ax.set_xlabel("EFC (equivalent full cycles)")
        ax.set_ylabel("SoH (%)")
        ax.set_title(f"Cell {c[5:11]} (domain {res[c]['dom']}): held-out MAE {res[c]['mae']:.2f} pts")
        sub.mkdir(parents=True, exist_ok=True)
        fig.savefig(sub / f"{k + 1:02d}_cell_{c[5:11]}.png")
        plt.close(fig)
    print("wrote", len(order), "per-cell figures in", sub)


def _load_any(m, model_dir):
    """Load a Model from any folder (not only models/<variant>)."""
    import lightgbm as lgb
    from src.soh_hybrid import reference as R
    folder = Path(model_dir)
    meta = json.loads((folder / "meta.json").read_text())
    m.names, m.end_hint = meta["names"], meta["end_hint"]
    m.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob("gbdt_*.txt"))]
    lib = np.load(folder / "library.npz")
    m.lib = R.Library(lib["Z"], lib["efc"].astype(float), lib["soh"].astype(float), lib["start"])


# ---------------------------------------------------------------- EVT figures
def gpd_qq(ax, x, title, unit):
    u, xi, sig, _ = fit_gpd(x, 0.90)
    z = np.sort(x[x > u] - u)
    n = len(z)
    pp = (np.arange(1, n + 1) - 0.5) / n
    theo = stats.genpareto.ppf(pp, xi, 0, sig)
    sims = np.sort(stats.genpareto.rvs(xi, 0, sig, size=(300, n), random_state=RNG), axis=1)
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    ax.fill_between(theo + u, lo + u, hi + u, color=BLUE, alpha=0.15, linewidth=0, label="90 % envelope")
    ax.plot(theo + u, z + u, linestyle="none", marker="o", markersize=4, color=BLUE,
            label="Exceedances")
    lim = [u, max(theo.max(), z.max()) + u]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--", label="Perfect fit")
    ax.set_title(f"{title}\nξ = {xi:+.2f}, threshold {u:.1f}", fontsize=10)
    ax.set_xlabel(f"GPD quantile ({unit})")
    ax.set_ylabel(f"Observed ({unit})")


def fig_qq(r, e):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    gpd_qq(axes[0], r.rate.to_numpy(), "Fade rate between check-ups", "pts/100 EFC")
    gpd_qq(axes[1], r.accel.dropna().to_numpy(), "Acceleration vs own past", "× past rate")
    gpd_qq(axes[2], e.under.to_numpy(), "Model optimistic error", "pts")
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_yscale("log")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("QQ plots of the Generalised Pareto fits (points on the dashed line = good fit)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.04)
    save(fig, "05_evt_qq_plots.png")


def fig_error_declustered(e):
    """Why the pooled error QQ bends (clustering) and the declustered fix (GEV on per-cell maxima)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    x = e.under.to_numpy()
    u, xi, sig, _ = fit_gpd(x, 0.90)
    big = e[e.under > u].sort_values("under")
    worst = big[big.under > 35].cell.value_counts().index[:2]
    z = big.under.to_numpy() - u
    n = len(z)
    theo = stats.genpareto.ppf((np.arange(1, n + 1) - 0.5) / n, xi, 0, sig) + u
    mask = big.cell.isin(worst).to_numpy()
    ax.plot(theo[mask], big.under.to_numpy()[mask], linestyle="none", marker="s", markersize=4,
            color=ORANGE, label=f"2 knee cells ({mask.sum()} of {len(mask)} values)", zorder=2)
    ax.plot(theo[~mask], big.under.to_numpy()[~mask], linestyle="none", marker="o", markersize=3,
            color=BLUE, label="129 other cells", zorder=3)
    lim = [u, theo.max()]
    ax.plot(lim, lim, color=INK2, linestyle="--", linewidth=1, label="Perfect fit")
    ax.set_xlabel("GPD quantile (pts)")
    ax.set_ylabel("Observed optimistic error (pts)")
    ax.set_title("Pooled errors: the bend is 2 cells\n(all values above 35 pts come from them)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    m = np.sort(e.groupby("cell").under.max().to_numpy())
    c, loc, sc = stats.genextreme.fit(m)
    n = len(m)
    theo = stats.genextreme.ppf((np.arange(1, n + 1) - 0.5) / n, c, loc, sc)
    sims = np.sort(stats.genextreme.rvs(c, loc, sc, size=(300, n), random_state=RNG), axis=1)
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    ax.fill_between(theo, lo, hi, color=BLUE, alpha=0.15, linewidth=0, label="90 % envelope")
    ax.plot(theo, m, linestyle="none", marker="o", markersize=4, color=BLUE, label="Worst error of each cell")
    lim = [theo.min(), theo.max()]
    ax.plot(lim, lim, color=INK2, linestyle="--", linewidth=1, label="Perfect fit")
    ax.set_xlabel("GEV quantile (pts)")
    ax.set_ylabel("Observed worst error per cell (pts)")
    ax.set_title(f"Declustered: one maximum per cell, GEV fit\nξ = {-c:+.2f}, 131 cells", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Model optimistic error: from a bent QQ plot to a straight one",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.04)
    save(fig, "11_error_declustered_gev.png")


def tail_panel(ax, x, title, unit):
    xs = np.sort(x)
    emp = 1 - np.arange(1, len(xs) + 1) / (len(xs) + 1)
    u, xi, sig, zeta = fit_gpd(x, 0.90)
    grid = np.linspace(u, xs.max() * 1.3, 200)
    gp = zeta * stats.genpareto.sf(grid - u, xi, 0, sig)
    nm = stats.norm.sf(grid, x.mean(), x.std())
    keep = xs >= np.quantile(x, 0.5)
    ax.plot(xs[keep], emp[keep], linestyle="none", marker="o", markersize=3, color=INK2,
            label="Observed")
    ax.plot(grid, gp, color=BLUE, label="EVT (GPD)")
    ax.plot(grid, np.maximum(nm, 1e-7), color=ORANGE, linestyle="--", label="Normal model")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(unit)
    ax.set_ylabel("P(value > x)")


def fig_tails(r, e):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    tail_panel(axes[0], r.rate.to_numpy(), "Sudden fade between check-ups", "Fade rate, pts / 100 EFC")
    tail_panel(axes[1], e.under.to_numpy(), "Model overestimating SoH", "Optimistic error, SoH pts")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Rare events: a normal model says 'impossible', the data and EVT disagree",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "06_evt_tail_probabilities.png")


def fig_weibull(d):
    life = d.groupby("cell_id").apply(
        lambda x: (x.EFC[x.soh_pct <= EOL].min(), 1) if (x.soh_pct <= EOL).any() else (x.EFC.max(), 0),
        include_groups=False)
    t = np.array([v[0] for v in life], float)
    f = np.array([v[1] for v in life], float)
    (k, lam), _ = weibull_fit(t, f)
    tt, F = km(t, f)
    grid = np.linspace(1, t.max() * 1.05, 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.step(tt, F, where="post", color=INK2, label="Kaplan–Meier (observed)")
    ax.plot(grid, 1 - np.exp(-(grid / lam) ** k), color=BLUE, label=f"Weibull fit (k = {k:.2f})")
    b10 = lam * (-np.log(0.9)) ** (1 / k)
    ax.axvline(b10, color=AQUA, linestyle=":", linewidth=1.5)
    ax.text(b10 + 40, 0.05, f"B10 = {b10:.0f} EFC", color=INK2, fontsize=9)
    ax.set_xlabel("EFC")
    ax.set_ylabel("Share of cells at end of life")
    ax.set_title("End of life (SoH ≤ 80 %)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]  # Weibull probability plot: straight line = Weibull
    ok = (F > 0) & (F < 1) & (f[np.argsort(t)] == 1)
    ax.plot(np.log(tt[ok]), np.log(-np.log(1 - F[ok])), linestyle="none", marker="o",
            markersize=4, color=INK2, label="Observed (Kaplan–Meier)")
    lg = np.log(grid)
    ax.plot(lg, k * (lg - np.log(lam)), color=BLUE, label="Weibull fit")
    ax.set_xlim(np.log(20), np.log(t.max() * 1.1))
    ax.set_ylim(-5, 2)
    ax.set_xlabel("log(EFC)")
    ax.set_ylabel("log(−log(1 − F))")
    ax.set_title("Weibull probability plot (straight line = Weibull)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "07_evt_weibull_end_of_life.png")


def fig_backtest():
    rows = [("Fade > 20", .0200, .0169, .0027), ("Fade > 30", .0097, .0081, 0),
            ("Fade > 50", .0030, .0031, 0), ("Accel > 5×", .0469, .0490, .1071),
            ("Accel > 10×", .0196, .0184, .0016), ("Accel > 20×", .0063, .0049, 0),
            ("Error > 10", .0378, .0382, .0243), ("Error > 15", .0170, .0174, .0014),
            ("Error > 20", .0102, .0086, 0), ("Error > 30", .0032, .0025, 0)]
    obs = np.array([r[1] for r in rows])
    gp = np.array([r[2] for r in rows])
    nm = np.maximum(np.array([r[3] for r in rows]), 1e-5)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    lim = [8e-6, 0.2]
    ax.plot(lim, lim, color=INK2, linestyle="--", linewidth=1)
    ax.plot(obs, gp, linestyle="none", marker="o", markersize=8, color=BLUE, label="EVT prediction")
    ax.plot(obs, nm, linestyle="none", marker="s", markersize=7, color=ORANGE,
            label="Normal-model prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 0.2)
    ax.set_ylim(*lim)
    ax.set_xlabel("Observed frequency on held-out cells")
    ax.set_ylabel("Predicted frequency (fitted on other cells)")
    ax.set_title("Out-of-sample backtest of rare-event probabilities")
    ax.text(0.0012, 2e-5, "Normal model: predicted ≈ 0\nfor events that happen 0.3–2 %",
            color=INK2, fontsize=8)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "08_evt_backtest.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-model", type=Path)
    parser.add_argument("--holdout-cells", type=Path)
    parser.add_argument("--only-predictions", action="store_true")
    args = parser.parse_args()
    d = read_train()
    if args.holdout_model and args.holdout_cells:
        fig_predictions(predict_cells(args.holdout_model, args.holdout_cells, d))
    if args.only_predictions:
        return
    fig_model_comparison()
    fig_selection_path()
    fig_grid()
    if args.holdout_model and args.holdout_cells:
        fig_forecasts(args.holdout_model, args.holdout_cells, d)
    r = intervals(d)
    e = pd.read_csv(RES / "cv_residuals_sample.csv")
    e = pd.DataFrame(dict(cell=e.cell_id, under=-e.err))
    fig_qq(r, e)
    fig_error_declustered(e)
    fig_tails(r, e)
    fig_weibull(d)
    fig_backtest()


if __name__ == "__main__":
    main()
