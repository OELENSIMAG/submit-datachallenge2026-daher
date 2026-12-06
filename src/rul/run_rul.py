"""Run the RUL study: evaluate the 4 variants, save tables and figures.
From the repo root: python -m src.rul.run_rul
Outputs: experiments/rul/*.csv, docs/figures_rul/*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .wiener import (LANDMARKS, ROOT, SOH_EOL, VARIANTS, build_cells, cu_increments, evaluate,  # noqa: E402
                     fit_bayes, fit_global_cu, fit_original, fit_power, folds, landmark_pairs,
                     read_train, summarise)

EXP = ROOT / "experiments/rul"
FIG = ROOT / "docs/figures_rul"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
VCOL = {"A_original": ORANGE, "B_global_cu": YELLOW, "C_bayes_cu": BLUE, "D_bayes_power": AQUA}
VLAB = {"A_original": "A  original script", "B_global_cu": "B  global drift, check-ups",
        "C_bayes_cu": "C  drift per cell (Bayes)", "D_bayes_power": "D  C on time t^b"}
LCOL = {95.0: BLUE, 90.0: ORANGE, 85.0: AQUA}
LMARK = {95.0: "o", 90.0: "s", 85.0: "^"}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def fig_noise(cells, mA, mB):
    """Why the original sigma is far too small: interpolated rows vs measured check-ups."""
    c = max(cells, key=lambda c: len(c["cu"]) if c["efc"][-1] < 1500 else 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    ax.plot(c["efc"], c["soh"], color=INK2, linewidth=1.5, label="soh_pct: one value per row (interpolated)")
    ax.plot(c["cu"][:, 0], c["cu"][:, 1], linestyle="none", marker="o", markersize=6, color=BLUE,
            label="Check-ups: the only measurements")
    ax.set_xlabel("EFC")
    ax.set_ylabel("SoH (%)")
    ax.set_title(f"Cell {c['cell'][5:11]}: rows are smooth interpolation", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    vals = [mA.sigma2, mB.sigma2]
    ax.bar([0, 1], vals, color=[ORANGE, YELLOW], width=0.55)
    for x, v in zip([0, 1], vals):
        ax.text(x, v * 1.15, f"{v:.1e}", ha="center", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-4)
    ax.set_xticks([0, 1], ["A: row increments", "B: check-up increments"], fontsize=9)
    ax.set_ylabel("Estimated σ² (per EFC)")
    ax.set_title(f"Noise is {mB.sigma2 / mA.sigma2:.0f}× larger when measured", fontsize=10)
    ax.grid(axis="x", visible=False)
    save(fig, "01_interpolated_vs_measured.png")


def fig_residual_qq(cells):
    """Are check-up increments Gaussian, as the Wiener model assumes? (per-cell drift removed)"""
    m = fit_bayes(cells)
    z = []
    for c in cells:
        dD, dt = cu_increments(c["cu"])
        if dt.sum() > 0:
            th = dD.sum() / dt.sum()
            z.append((dD - th * dt) / np.sqrt(m.sigma2 * dt))
    z = np.sort(np.concatenate(z))
    n = len(z)
    theo = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot(theo, z, linestyle="none", marker="o", markersize=3, color=BLUE, label="Check-up increments")
    ax.plot([-4, 4], [-4, 4], color=INK2, linestyle="--", linewidth=1, label="Gaussian (Wiener assumption)")
    ax.set_xlabel("Normal quantile")
    ax.set_ylabel("Standardised increment")
    ax.set_title("Wiener check: Gaussian increments?", fontsize=10)
    ax.text(3.9, -3.6, f"{n} increments\nheavy tails: sudden fades (knees)\nand capacity recoveries",
            color=INK2, fontsize=8, ha="right")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "02_wiener_residual_qq.png")


def fig_pred_vs_true(res):
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharex=True, sharey=True)
    for ax, (v, g) in zip(axes, res.groupby("variant", sort=False)):
        for L in LANDMARKS:
            s = g[g.landmark == L]
            ax.plot(s.rul_true, s["median"], linestyle="none", marker=LMARK[L], markersize=4,
                    color=LCOL[L], alpha=0.8, label=f"From SoH {L:.0f} %")
        ax.plot([5, 5000], [5, 5000], color=INK2, linestyle="--", linewidth=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(5, 5000)
        ax.set_ylim(5, 5000)
        ax.set_title(VLAB[v], fontsize=10)
        ax.set_xlabel("True RUL (EFC)")
    axes[0].set_ylabel("Predicted RUL, median (EFC)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Predicted vs true remaining useful life to SoH 80 % (dashed = perfect)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "03_predicted_vs_true.png")


def fig_metrics(summ):
    s = summ[summ.landmark != "all"].copy()
    s["landmark"] = s.landmark.astype(float)
    variants = list(VARIANTS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    w = 0.2
    for ax, col, title, ylab in [
            (axes[0], "median_ae", "Typical error (median |pred − true|)", "EFC"),
            (axes[1], "coverage_90", "Coverage of the 90 % interval", "Share of true RUL inside"),
            (axes[2], "bias_ratio", "Bias (median of predicted / true)", "Ratio")]:
        for j, v in enumerate(variants):
            g = s[s.variant == v].set_index("landmark").reindex(LANDMARKS)
            x = np.arange(3) + (j - 1.5) * w
            ax.bar(x, g[col], width=w * 0.9, color=VCOL[v], label=VLAB[v])
        ax.set_xticks(range(3), [f"From SoH {L:.0f} %" for L in LANDMARKS], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    axes[1].axhline(0.9, color=INK, linestyle="--", linewidth=1)
    axes[1].text(2.45, 0.92, "target 90 %", color=INK2, fontsize=8, ha="right")
    axes[2].axhline(1.0, color=INK, linestyle="--", linewidth=1)
    axes[2].text(2.45, 1.03, "unbiased", color=INK2, fontsize=8, ha="right")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, "04_metrics.png")


def fig_population(cells, pairs, mA, mB):
    L = 90.0
    true = pairs[pairs.landmark == L].rul_true.to_numpy()
    a = (L - SOH_EOL) / 100
    grid = np.linspace(1, np.quantile(true, 0.98) * 1.2, 400)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(true, bins=40, density=True, color=GRID, edgecolor=AXIS, label="True RUL of the 126 cells")
    for m, col, lab in [(mA, ORANGE, "A: inverse Gaussian, original σ"),
                        (mB, YELLOW, "B: inverse Gaussian, measured σ")]:
        mean, shape = a / m.theta, a ** 2 / m.sigma2
        ax.plot(grid, stats.invgauss.pdf(grid, mean / shape, scale=shape), color=col, label=lab)
    ax.set_xlabel("RUL from SoH 90 % to 80 % (EFC)")
    ax.set_ylabel("Density")
    ax.set_title("One global drift gives one distribution for every cell", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "05_population_rul.png")


def fig_examples(cells, res):
    r = res[res.variant == "C_bayes_cu"].copy()
    r["err"] = (r["median"] - r.rul_true).abs() / r.rul_true
    per = r.groupby("cell").err.mean().sort_values()
    picks = [per.index[len(per) // 10], per.index[len(per) // 2], per.index[-len(per) // 10]]
    by = {c["cell"]: c for c in cells}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, cid, lab in zip(axes, picks, ["Good", "Typical", "Poor"]):
        c = by[cid]
        ax.plot(c["efc"], c["soh"], color=INK2, linewidth=1.5, label="True SoH")
        ax.plot(c["cu"][:, 0], c["cu"][:, 1], linestyle="none", marker="o", markersize=4, color=INK,
                label="Check-ups")
        ax.axhline(SOH_EOL, color=AXIS, linewidth=1)
        ax.axvline(c["eol"], color=INK, linestyle=":", linewidth=1.2, label="True end of life")
        for k, row in enumerate(r[r.cell == cid].itertuples()):
            y = SOH_EOL - 1.2 - 1.6 * k
            col = LCOL[row.landmark]
            ax.plot([row.efc_landmark + row.q05, row.efc_landmark + row.q95], [y, y], color=col, linewidth=3,
                    solid_capstyle="round", label=f"From SoH {row.landmark:.0f} %: 90 % interval")
            ax.plot(row.efc_landmark + row.median, y, marker="|", markersize=12, color=INK)
            ax.plot(row.efc_landmark, row.landmark, marker=LMARK[row.landmark], markersize=7, color=col)
        ax.set_title(f"{lab} cell ({cid[5:11]}), variant C", fontsize=10)
        ax.set_xlabel("EFC")
    axes[0].set_ylabel("SoH (%)")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Predicted end of life (bars below the 80 % line, | = median) vs true end of life",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "06_examples.png")


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    cells = build_cells(read_train())
    pairs = landmark_pairs(cells)
    fold = folds(cells)
    res = evaluate(cells, pairs, fold)
    summ = summarise(res)
    res.to_csv(EXP / "landmark_predictions.csv", index=False)
    summ.round(4).to_csv(EXP / "summary.csv", index=False)
    mA, mB, mC, mD = fit_original(cells), fit_global_cu(cells), fit_bayes(cells), fit_power(cells)
    params = {"A_original": vars(mA), "B_global_cu": vars(mB), "C_bayes_cu": vars(mC), "D_bayes_power": vars(mD)}
    (EXP / "parameters_all_cells.json").write_text(json.dumps(params, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    fig_noise(cells, mA, mB)
    fig_residual_qq(cells)
    fig_pred_vs_true(res)
    fig_metrics(summ)
    fig_population(cells, pairs, mA, mB)
    fig_examples(cells, res)


if __name__ == "__main__":
    main()
