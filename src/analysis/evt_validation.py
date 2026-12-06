"""Tests of the extreme value models of evt_analysis.py.

1. Threshold choice   - GPD shape xi refitted over a range of thresholds (should be flat)
                        and mean excess above u (should be linear in u for a GPD).
2. Goodness of fit    - Anderson-Darling (GPD exceedances) and Kolmogorov-Smirnov
                        (censored Weibull vs Kaplan-Meier); p-values by parametric
                        bootstrap with refitting (the classical tables assume known parameters).
3. Out-of-sample      - the 5 cell folds of the forecaster's CV: fit on 4 folds, predict the
   backtest             exceedance frequency of fixed levels on the held-out cells, compare
                        with what happens (Kupiec likelihood-ratio test + cell-bootstrap
                        interval, since events of one cell are dependent). Same backtest for
                        a normal model, as a reference.
Usage (repo root): python -m src.analysis.evt_validation
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .evt_analysis import EOL, intervals, read_train, weibull_fit

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/soh_hybrid/results"
RNG = np.random.default_rng(1)
NB = 200


def fit_gpd(x, qu):
    u = np.quantile(x, qu)
    xi, _, sig = stats.genpareto.fit(x[x > u] - u, floc=0)
    return u, xi, sig, np.mean(x > u)


def sf(level, u, xi, sig, zeta):
    return zeta * stats.genpareto.sf(level - u, xi, 0, sig)


def anderson_darling(z, xi, sig):
    z = np.sort(z)
    F = np.clip(stats.genpareto.cdf(z, xi, 0, sig), 1e-12, 1 - 1e-12)
    i = np.arange(1, len(z) + 1)
    return -len(z) - np.mean((2 * i - 1) * (np.log(F) + np.log(1 - F[::-1])))


# ---------- 1 + 2 : threshold choice and goodness of fit ----------
def check_gpd(name, x):
    print(f"[{name}] n = {len(x)}")
    rows = []
    for q in (0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
        u, xi, sig, _ = fit_gpd(x, q)
        rows.append(f"q{int(q * 100)}: u={u:.2f} xi={xi:+.2f} mean excess={np.mean(x[x > u] - u):.2f}")
    print("  threshold stability: " + " | ".join(rows))
    u, xi, sig, _ = fit_gpd(x, 0.90)
    z = x[x > u] - u
    ad = anderson_darling(z, xi, sig)
    ks = stats.kstest(z, "genpareto", args=(xi, 0, sig)).statistic
    sims_ad, sims_ks = [], []
    for _ in range(NB):
        zs = stats.genpareto.rvs(xi, 0, sig, size=len(z), random_state=RNG)
        a, _, b = stats.genpareto.fit(zs, floc=0)
        sims_ad.append(anderson_darling(zs, a, b))
        sims_ks.append(stats.kstest(zs, "genpareto", args=(a, 0, b)).statistic)
    p_ad, p_ks = np.mean(np.array(sims_ad) >= ad), np.mean(np.array(sims_ks) >= ks)
    print(f"  GPD fit at q90: Anderson-Darling {ad:.3f} (bootstrap p = {p_ad:.2f}), "
          f"KS {ks:.3f} (p = {p_ks:.2f})  -> {'not rejected' if min(p_ad, p_ks) > 0.05 else 'REJECTED'} at 5 %")


def km(t, f):
    order = np.argsort(t)
    t, f = t[order], f[order]
    at_risk = len(t) - np.arange(len(t))
    surv = np.cumprod(1 - f / at_risk)
    return t, 1 - surv


def check_weibull(t, f, end):
    def ks_stat(t, f):
        (k, lam), _ = weibull_fit(t, f)
        tt, F_km = km(t, f)
        F_w = 1 - np.exp(-(tt / lam) ** k)
        return np.max(np.abs(F_km - F_w)[f[np.argsort(t)] == 1]), k, lam
    d, k, lam = ks_stat(t, f)
    sims = []
    for _ in range(NB):
        ts = lam * RNG.weibull(k, len(t))
        fs = (ts <= end).astype(float)  # a failure is seen only before the series ends
        sims.append(ks_stat(np.minimum(ts, end), fs)[0])
    p = np.mean(np.array(sims) >= d)
    print(f"[end of life] Weibull vs Kaplan-Meier: KS {d:.3f} (bootstrap p = {p:.2f}) "
          f"-> {'not rejected' if p > 0.05 else 'REJECTED'} at 5 %")


# ---------- 3 : out-of-sample backtest by cell folds ----------
def kupiec(n, x, p):
    if p <= 0 or p >= 1:
        return np.nan
    ph = min(max(x / n, 1e-12), 1 - 1e-12)
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - ph) - x * np.log(ph))
    return 1 - stats.chi2.cdf(lr, 1)


def backtest(name, df, col, levels, fold):
    print(f"[{name}] fit on 4 folds, test on the 5th (all held-out cells pooled)")
    print(f"  {'level':>7} {'observed':>9} {'GPD pred':>9} {'Kupiec p':>9} {'obs 90% CI (cells)':>20} "
          f"{'normal pred':>11}")
    pred_g = {L: [] for L in levels}
    pred_n = {L: [] for L in levels}
    hit = {L: [] for L in levels}
    cells = []
    for k in range(5):
        tr = df[df.cell.map(fold) != k][col].dropna().to_numpy()
        te = df[df.cell.map(fold) == k].dropna(subset=[col])
        u, xi, sig, zeta = fit_gpd(tr, 0.90)
        for L in levels:
            pred_g[L] += [sf(L, u, xi, sig, zeta)] * len(te)
            pred_n[L] += [stats.norm.sf(L, tr.mean(), tr.std())] * len(te)
            hit[L] += list(te[col].to_numpy() > L)
        cells += list(te.cell)
    cells = np.array(cells)
    ids = np.unique(cells)
    groups = [np.nonzero(cells == c)[0] for c in ids]
    for L in levels:
        h, pg, pn = np.array(hit[L]), np.mean(pred_g[L]), np.mean(pred_n[L])
        boot = [h[np.concatenate([groups[i] for i in RNG.integers(0, len(ids), len(ids))])].mean()
                for _ in range(NB)]
        lo, hi = np.percentile(boot, [5, 95])
        flag = "ok" if lo <= pg <= hi else "MISS"
        print(f"  {L:7.1f} {h.mean():9.4f} {pg:9.4f} {kupiec(len(h), h.sum(), pg):9.3f} "
              f"[{lo:.4f}, {hi:.4f}] {flag:>4} {pn:9.4f}")


def backtest_weibull(t, f, cell_ids, fold):
    print("[end of life] fit on 4 folds, test on the 5th")
    rows = []
    for k in range(5):
        tr = np.array([fold[c] != k for c in cell_ids])
        (kk, lam), _ = weibull_fit(t[tr], f[tr])
        b10 = lam * (-np.log(0.9)) ** (1 / kk)
        te = ~tr
        rows.append((b10, np.sum((t[te] <= b10) & (f[te] == 1)), te.sum(),
                     1 - np.exp(-(100 / lam) ** kk), np.sum((t[te] <= 100) & (f[te] == 1))))
    r = np.array(rows)
    n = r[:, 2].sum()
    print(f"  B10 predicted on train folds ({r[:, 0].min():.0f}-{r[:, 0].max():.0f} EFC): "
          f"{r[:, 1].sum():.0f}/{n:.0f} held-out cells failed before it = {r[:, 1].sum() / n:.1%} "
          f"(expected 10 %, Kupiec p = {kupiec(n, r[:, 1].sum(), 0.10):.2f})")
    exp100 = np.sum(r[:, 3] * r[:, 2]) / n
    print(f"  end of life before 100 EFC: observed {r[:, 4].sum() / n:.1%}, predicted {exp100:.1%} "
          f"(Kupiec p = {kupiec(n, r[:, 4].sum(), exp100):.2f})")


def main():
    folds = pd.read_csv(RES / "cv_cell_folds.csv")
    fold = dict(zip(folds.cell_id, folds.test_fold))
    d = read_train()
    life = d.groupby("cell_id").apply(
        lambda x: (x.EFC[x.soh_pct <= EOL].min(), 1, x.EFC.max()) if (x.soh_pct <= EOL).any()
        else (x.EFC.max(), 0, x.EFC.max()), include_groups=False)
    t, f, end = (np.array([v[i] for v in life], float) for i in range(3))
    r = intervals(d)
    e = pd.read_csv(RES / "cv_residuals_sample.csv")
    e = pd.DataFrame(dict(cell=e.cell_id, under=-e.err))

    print("=== 1-2. THRESHOLD CHOICE AND GOODNESS OF FIT ===")
    check_weibull(t, f, end)
    check_gpd("fade rate, pts/100 EFC", r.rate.to_numpy())
    check_gpd("acceleration, x past rate", r.accel.dropna().to_numpy())
    check_gpd("model optimistic error, pts", e.under.to_numpy())
    print("\n=== 3. OUT-OF-SAMPLE BACKTEST (cell folds of the forecaster's CV) ===")
    backtest_weibull(t, f, np.array(life.index), fold)
    backtest("fade rate, pts/100 EFC", r, "rate", [20, 30, 50], fold)
    backtest("acceleration, x past rate", r, "accel", [5, 10, 20], fold)
    backtest("model optimistic error, pts", e, "under", [10, 15, 20, 30], fold)


if __name__ == "__main__":
    main()
