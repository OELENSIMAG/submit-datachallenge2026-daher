"""Rare events in battery ageing with extreme value theory (EVT).

Part 1 - End of life (SoH <= 80 %): lifetime is set by the weakest link, so the EVT
         limit law for minima (Weibull) is fitted, with right censoring for cells that
         never reach 80 %. Gives B1/B10 lives (EFC by which 1 % / 10 % of cells fail).
Part 2 - Sudden degradation: fade rate between two consecutive check-ups (SoH points
         per 100 EFC). Peaks-over-threshold with a Generalised Pareto Distribution (GPD)
         estimates the probability of fade rates never or rarely seen in the data.
         Done on the absolute rate and on the rate relative to the cell's own past
         ("acceleration", the knee events the forecaster misses).
Part 3 - (optional, --residuals FILE) tail of the forecaster's optimistic errors
         (predicted SoH above the truth), from cross-validation residuals.
Confidence intervals: bootstrap over cells (intervals of one cell are not independent).
Usage (repo root): python -m src.analysis.evt_analysis [--residuals FILE.csv]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]  # repo root (train.parquet)
EOL, B, RNG = 80.0, 500, np.random.default_rng(0)


def read_train():
    try:
        return pd.read_parquet(ROOT / "train.parquet")
    except OSError:
        import polars
        return polars.read_parquet(ROOT / "train.parquet").to_pandas()


def boot(cells, stat):
    """Percentile 90 % interval of stat(resampled cells)."""
    ids = np.unique(cells)
    vals = []
    for _ in range(B):
        pick = RNG.choice(ids, len(ids))
        try:
            vals.append(stat(pick))
        except Exception:
            continue
    return np.nanpercentile(vals, [5, 95], axis=0)


# ---------- Part 1: censored Weibull lifetime ----------
def weibull_fit(t, failed):
    def nll(p):
        k, lam = np.exp(p)
        z = (t / lam) ** k
        return -(np.sum(failed * (np.log(k / lam) + (k - 1) * np.log(t / lam))) - np.sum(z))
    res = optimize.minimize(nll, [0.0, np.log(np.median(t))], method="Nelder-Mead")
    return np.exp(res.x), res.fun


def lognorm_nll(t, failed):
    def nll(p):
        mu, s = p[0], np.exp(p[1])
        return -(np.sum(failed * stats.norm.logpdf(np.log(t), mu, s) - failed * np.log(t))
                 + np.sum((1 - failed) * stats.norm.logsf(np.log(t), mu, s)))
    return optimize.minimize(nll, [np.log(np.median(t)), 0.0], method="Nelder-Mead").fun


def part1(d):
    life = d.groupby("cell_id").apply(
        lambda x: (x.EFC[x.soh_pct <= EOL].min(), 1) if (x.soh_pct <= EOL).any() else (x.EFC.max(), 0),
        include_groups=False)
    t = np.array([v[0] for v in life]); f = np.array([v[1] for v in life], float)
    (k, lam), nll_w = weibull_fit(t, f)
    q = lambda p, k=k, lam=lam: lam * (-np.log(1 - p)) ** (1 / k)
    idx = {c: i for i, c in enumerate(life.index)}

    def stat(pick):
        ii = [idx[c] for c in pick]
        (kk, ll), _ = weibull_fit(t[ii], f[ii])
        return [kk, q(0.01, kk, ll), q(0.10, kk, ll), 1 - np.exp(-(100 / ll) ** kk)]
    ci = boot(np.array(life.index), stat)
    print("PART 1 - END OF LIFE (SoH <= 80 %)")
    print(f"  cells: {len(t)}, reached 80 %: {int(f.sum())}, censored: {int(len(t) - f.sum())}")
    print(f"  Weibull shape k = {k:.2f} [{ci[0][0]:.2f}, {ci[1][0]:.2f}], scale = {lam:.0f} EFC")
    print(f"  AIC Weibull {2 * nll_w + 4:.1f} vs log-normal {2 * lognorm_nll(t, f) + 4:.1f} (lower is better)")
    print(f"  B10 life = {q(0.10):.0f} EFC [{ci[0][2]:.0f}, {ci[1][2]:.0f}]   (empirical: "
          f"{np.sum((t <= q(0.10)) & (f == 1)) / len(t):.1%} of cells failed by then)")
    print(f"  B1 life  = {q(0.01):.0f} EFC [{ci[0][1]:.0f}, {ci[1][1]:.0f}]   (extrapolated)")
    p100 = 1 - np.exp(-(100 / lam) ** k)
    print(f"  P(end of life before 100 EFC) = {p100:.1%} [{ci[0][3]:.1%}, {ci[1][3]:.1%}]")
    trend = "decreasing (early failures dominate)" if k < 1 else "increasing (wear-out)"
    print(f"  hazard rate is {trend}; k near 1 reflects mixed usage conditions, not one cell type\n")


# ---------- Part 2: GPD on fade rates between check-ups ----------
def intervals(d):
    rows = []
    for c, x in d.sort_values(["cell_id", "point_index"]).groupby("cell_id"):
        cu = x.drop_duplicates("EFC_last_cu")[["EFC_last_cu", "soh_last_cu"]].to_numpy()
        rates = []
        for k in range(1, len(cu)):
            dE = cu[k, 0] - cu[k - 1, 0]
            rate = 100 * (cu[k - 1, 1] - cu[k, 1]) / dE
            if k > 1 and dE >= 10:  # first interval = formation/break-in fade, not a failure
                past = np.median(rates) if len(rates) >= 2 else np.nan
                rows.append((c, rate, rate / past if past > 0 else np.nan))
            if k > 1:
                rates.append(rate)
    return pd.DataFrame(rows, columns=["cell", "rate", "accel"])


def gpd(x, qu):
    u = np.quantile(x, qu)
    xi, _, sigma = stats.genpareto.fit(x[x > u] - u, floc=0)
    return u, xi, sigma, np.mean(x > u)


def tail_prob(level, u, xi, sigma, zeta):
    return zeta * stats.genpareto.sf(level - u, xi, 0, sigma)


def part2_one(r, col, unit, levels, qu=0.90):
    x = r[col].dropna().to_numpy(); cells = r.loc[r[col].notna(), "cell"].to_numpy()
    u, xi, sigma, zeta = gpd(x, qu)
    print(f"  [{col}] {len(x)} observations, threshold u = {u:.2f} {unit} (q{int(qu * 100)})")
    print("  shape xi by threshold: " + ", ".join(
        f"q{int(q * 100)}: {gpd(x, q)[1]:+.2f}" for q in (0.85, 0.90, 0.95)) + "   (xi > 0 = heavy tail)")
    lx = np.log(x[x > 0]); mu, s = lx.mean(), lx.std()

    def stat(pick):
        m = np.concatenate([x[cells == c] for c in pick])
        uu, a, b, z = gpd(m, qu)
        return [a] + [tail_prob(L, uu, a, b, z) for L in levels]
    ci = boot(cells, stat)
    print(f"  xi = {xi:+.2f} [{ci[0][0]:+.2f}, {ci[1][0]:+.2f}]")
    print(f"  {'level':>8} {'empirical':>10} {'GPD':>9} {'GPD 90% CI':>20} {'normal':>9} {'lognormal':>9}")
    for j, L in enumerate(levels):
        print(f"  {L:8.0f} {np.mean(x > L):10.4f} {tail_prob(L, u, xi, sigma, zeta):9.4f} "
              f"[{ci[0][j + 1]:.4f}, {ci[1][j + 1]:.4f}] {stats.norm.sf(L, x.mean(), x.std()):9.4f} "
              f"{stats.norm.sf(np.log(L), mu, s):9.4f}")
    for n in (100, 1000):
        p = 1 / n
        lvl = u + sigma / xi * ((zeta / p) ** xi - 1) if abs(xi) > 1e-6 else u + sigma * np.log(zeta / p)
        print(f"  1-in-{n} level: {lvl:.1f} {unit}")
    print()


def part3(path):
    e = pd.read_csv(path)  # columns: cell_id, err = truth - prediction (negative = model too optimistic)
    # up to 400 pairs per cell: same weight per cell (as the macro MAE) and a tractable bootstrap
    e = e.groupby("cell_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 400), random_state=0))
    r = pd.DataFrame(dict(cell=e["cell_id"].to_numpy(), under=-e["err"].to_numpy()))
    print("PART 3 - TAIL OF THE FORECASTER'S OPTIMISTIC ERRORS (predicted SoH above truth)")
    part2_one(r, "under", "pts", [5, 10, 15, 20])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residuals", type=Path)
    args = parser.parse_args()
    d = read_train()
    part1(d)
    r = intervals(d)
    print("PART 2 - SUDDEN DEGRADATION BETWEEN CHECK-UPS (POT / GPD)")
    part2_one(r, "rate", "pts/100 EFC", [20, 30, 50, 100])
    part2_one(r, "accel", "x past rate", [3, 5, 10, 20])
    if args.residuals:
        part3(args.residuals)


if __name__ == "__main__":
    main()
