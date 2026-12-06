"""Four simple figures explaining what the original script predicts -> docs/figures_rul/simple/
From the repo root: python -m src.rul.simple_plots   (run src.rul.run_rul first)
"""
import numpy as np
import pandas as pd
from scipy import stats

from .run_rul import AQUA, AXIS, BLUE, EXP, FIG, GRID, INK, INK2, ORANGE, YELLOW, plt
from .wiener import (SOH_EOL, build_cells, crossing_efc, fit_global_cu, fit_original, read_train)

OUT = FIG / "simple"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def ig(a, m):
    mean, shape = a / m.theta, a ** 2 / m.sigma2
    return stats.invgauss(mean / shape, scale=shape)


def fig_assumption(cells, mA):
    """S1: what the script assumes a cell does after SoH 90 % vs what cells really do."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for c in cells:
        t90 = crossing_efc(c["efc"], c["soh"], 90.0)
        if t90 is None:
            continue
        keep = c["efc"] >= t90
        ax.plot(c["efc"][keep] - t90, c["soh"][keep], color=AXIS, linewidth=0.8, alpha=0.7)
    rng = np.random.default_rng(0)
    t = np.arange(0, 1500, 1.0)
    for k in range(30):
        D = mA.theta * t + np.sqrt(mA.sigma2) * np.cumsum(rng.normal(0, 1, len(t)))
        ax.plot(t, 90 - 100 * D, color=ORANGE, linewidth=1, alpha=0.8)
    ax.axhline(SOH_EOL, color=INK, linewidth=1.2, linestyle="--")
    ax.text(1480, SOH_EOL + 0.6, "end of life: SoH 80 %", ha="right", color=INK, fontsize=9)
    ax.plot([], [], color=AXIS, label="126 real cells, from the moment they reach 90 %")
    ax.plot([], [], color=ORANGE, label="30 cells simulated by the script (θ, σ of the script)")
    ax.set_xlim(0, 1500)
    ax.set_ylim(55, 92)
    ax.set_xlabel("EFC after reaching SoH 90 %")
    ax.set_ylabel("SoH (%)")
    ax.set_title("What the script assumes vs what cells really do")
    ax.legend(loc="lower left", fontsize=9)
    save(fig, "S1_script_assumption_vs_reality.png")


def fig_two_cells(cells, mA):
    """S2: two cells, same prediction - one dies much earlier, one much later."""
    rows = []
    for c in cells:
        t90 = crossing_efc(c["efc"], c["soh"], 90.0)
        if t90 is not None and c["eol"] is not None:
            rows.append((c, t90, c["eol"] - t90))
    rows.sort(key=lambda r: r[2])
    picks = [rows[len(rows) // 8], rows[-len(rows) // 8]]
    d = ig(0.10, mA)
    q05, q50, q95 = d.ppf([0.05, 0.5, 0.95])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (c, t90, rul), lab in zip(axes, picks, ["A short-lived cell", "A long-lived cell"]):
        ax.plot(c["efc"], c["soh"], color=INK2, linewidth=1.8, label="True SoH")
        ax.axhline(SOH_EOL, color=INK, linewidth=1, linestyle="--")
        ax.plot(t90, 90, marker="o", markersize=9, color=BLUE, label="Prediction made here (SoH 90 %)")
        grid = np.linspace(q05 * 0.7, q95 * 1.3, 300)
        dens = d.pdf(grid)
        ax.fill_between(t90 + grid, SOH_EOL, SOH_EOL + 6 * dens / dens.max(), color=ORANGE, alpha=0.5,
                        linewidth=0, label="Script: where end of life should be")
        ax.axvline(c["eol"], color=INK, linestyle=":", linewidth=1.5, label="True end of life")
        ax.annotate(f"script: {q50:.0f} EFC left\n(90 % sure: {q05:.0f}–{q95:.0f})",
                    xy=(t90 + q50, SOH_EOL + 6), xytext=(t90 + q50, SOH_EOL + 11), ha="center",
                    fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
        ax.text(c["eol"], 70.5, f" truth: {rul:.0f} EFC left", color=INK, fontsize=9)
        ax.set_title(f"{lab} ({c['cell'][5:11]})", fontsize=10)
        ax.set_xlabel("EFC")
        ax.set_xlim(0, max(c["eol"], t90 + q95) * 1.25)
        ax.set_ylim(68, 101)
    axes[0].set_ylabel("SoH (%)")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Same prediction for every cell: the script does not look at the cell's history",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "S2_same_prediction_for_every_cell.png")


def caterpillar(ax, true, q05, q95, title, color):
    order = np.argsort(true)
    t = true[order]
    x = np.arange(len(t))
    inside = (t >= q05) & (t <= q95)
    ax.axhspan(q05, q95, color=color, alpha=0.25, linewidth=0)
    ax.plot(x[inside], t[inside], linestyle="none", marker="o", markersize=5, color=BLUE,
            label=f"Inside the interval: {inside.sum()} of {len(t)}")
    ax.plot(x[~inside], t[~inside], linestyle="none", marker="x", markersize=5, color=INK2,
            label=f"Outside: {(~inside).sum()}")
    ax.set_yscale("log")
    ax.set_ylim(10, 4000)
    ax.set_xlabel("Cells, sorted by true remaining life")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.text(len(t) - 1, q05 / 1.3, f"script's 90 % interval: {q05:.0f}–{q95:.0f} EFC", ha="right",
            va="top", color=INK2, fontsize=8)


def fig_caterpillar(res, mA, mB):
    """S3: true RUL of every cell vs the script's 90 % interval (landmark 90 %)."""
    a = res[(res.variant == "A_original") & (res.landmark == 90.0)]
    true = a.rul_true.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    qa = ig(0.10, mA).ppf([0.05, 0.95])
    qb = ig(0.10, mB).ppf([0.05, 0.95])
    caterpillar(axes[0], true, *qa, "Original script (noise from interpolated SoH)", ORANGE)
    caterpillar(axes[1], true, *qb, "Same script, noise from measured check-ups", YELLOW)
    axes[0].set_ylabel("True remaining life from SoH 90 % (EFC)")
    fig.suptitle("Each dot is a cell. The band is the script's 90 % interval: it should contain 90 % of the dots",
                 x=0.01, ha="left", fontsize=11, color=INK, y=1.03)
    save(fig, "S3_true_life_vs_interval.png")


def fig_outcomes(res):
    """S4: for each landmark, share of cells that died earlier / inside / later than predicted."""
    rows = []
    for v, lab in [("A_original", "Original script"), ("B_global_cu", "Noise from check-ups"),
                   ("C_bayes_cu", "Drift per cell")]:
        for L in (95.0, 90.0, 85.0):
            g = res[(res.variant == v) & (res.landmark == L)]
            rows.append((f"{lab}\nfrom SoH {L:.0f} %", (g.rul_true < g.q05).mean(),
                         ((g.rul_true >= g.q05) & (g.rul_true <= g.q95)).mean(), (g.rul_true > g.q95).mean()))
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(rows))[::-1]
    early = np.array([r[1] for r in rows])
    ins = np.array([r[2] for r in rows])
    late = np.array([r[3] for r in rows])
    ax.barh(y, early, color=ORANGE, height=0.6, label="Died earlier than predicted")
    ax.barh(y, ins, left=early, color=BLUE, height=0.6, label="Inside the 90 % interval")
    ax.barh(y, late, left=early + ins, color=AQUA, height=0.6, label="Lived longer than predicted")
    for yi, e, i in zip(y, early, ins):
        ax.text(e + i / 2, yi, f"{i:.0%}", ha="center", va="center", color="#ffffff", fontsize=9,
                fontweight="bold")
    ax.axvline(0.9, color=INK, linestyle="--", linewidth=1)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of cells")
    ax.set_title("Did the true end of life fall inside the predicted interval? (target 90 %)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "S4_outcomes.png")


def main():
    cells = build_cells(read_train())
    res = pd.read_csv(EXP / "landmark_predictions.csv")
    mA, mB = fit_original(cells), fit_global_cu(cells)
    fig_assumption(cells, mA)
    fig_two_cells(cells, mA)
    fig_caterpillar(res, mA, mB)
    fig_outcomes(res)


if __name__ == "__main__":
    main()
