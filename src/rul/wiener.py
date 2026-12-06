"""Remaining useful life (RUL) with a Wiener degradation process.

Degradation D = 1 - SoH/100 is modelled as D(t) = D(t0) + theta * (t - t0) + sigma * B(t - t0),
t in EFC, B a standard Brownian motion. The RUL from a landmark (SoH = L) to end of life
(SoH = 80 %) is the first passage time of D through D_EOL, which is inverse Gaussian:
    RUL ~ IG(mean = a / theta, shape = a^2 / sigma^2),   a = (L - 80) / 100.

Three estimators of (theta, sigma^2), all evaluated with the same landmark protocol:
  A  "original"  : the team's script - one global drift, increments of the interpolated
                   SoH (soh_pct, one per row), fitted on all cells (in-sample).
  B  "global_cu" : one global drift, increments between measured check-ups, cross-validated.
  C  "bayes_cu"  : one drift PER CELL, updated from the cell's own check-ups before the
                   landmark (Gaussian prior learned on the training cells), cross-validated.
  D  "bayes_power": C on the transformed time Lambda(t) = t^b (time-scaled Wiener process),
                   b estimated by profile likelihood on the training cells, cross-validated.
                   Captures the fast-then-slow fade that a constant drift cannot.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import invgauss

ROOT = Path(__file__).resolve().parents[2]
SOH_EOL = 80.0
LANDMARKS = (95.0, 90.0, 85.0)
QUANTILES = (0.05, 0.5, 0.95)


def read_train():
    try:
        return pd.read_parquet(ROOT / "train.parquet")
    except OSError:  # pyarrow 19 cannot read this file; polars can
        import polars
        return polars.read_parquet(ROOT / "train.parquet").to_pandas()


# ---------------------------------------------------------------- data per cell
def crossing_efc(efc, soh, level):
    """First EFC where the interpolated SoH reaches `level` (linear between rows), or None."""
    below = np.nonzero((soh[:-1] > level) & (soh[1:] <= level))[0]
    if not below.size:
        return None
    i = below[0]
    return efc[i] + (level - soh[i]) * (efc[i + 1] - efc[i]) / (soh[i + 1] - soh[i])


def checkups(x):
    """Distinct measured check-ups (EFC, SoH) of one cell, in order."""
    cu = x.drop_duplicates("EFC_last_cu")[["EFC_last_cu", "soh_last_cu"]].to_numpy(float)
    return cu[np.argsort(cu[:, 0])]


def cu_increments(cu, until=np.inf, skip_first=True):
    """Degradation increments between consecutive check-ups with EFC <= until.
    The first interval (formation / break-in fade) is skipped by default."""
    cu = cu[cu[:, 0] <= until]
    dt = np.diff(cu[:, 0])
    dD = -np.diff(cu[:, 1]) / 100.0
    keep = dt > 0
    if skip_first and len(dt):
        keep[0] = False
    return dD[keep], dt[keep]


def build_cells(df):
    cells = []
    for (dom, c), x in df.sort_values(["cell_id", "EFC"]).groupby(["domain_id", "cell_id"]):
        efc, soh = x.EFC.to_numpy(float), x.soh_pct.to_numpy(float)
        cells.append(dict(cell=c, dom=dom, efc=efc, soh=soh, cu=checkups(x),
                          eol=crossing_efc(efc, soh, SOH_EOL)))
    return cells


def landmark_pairs(cells):
    """(cell index, landmark, EFC at landmark, true RUL) - same protocol as the original script."""
    rows = []
    for i, c in enumerate(cells):
        if c["eol"] is None:
            continue
        for L in LANDMARKS:
            tL = crossing_efc(c["efc"], c["soh"], L)
            if tL is not None and c["eol"] - tL > 0:
                rows.append((i, L, tL, c["eol"] - tL))
    return pd.DataFrame(rows, columns=["i", "landmark", "efc_landmark", "rul_true"])


def folds(cells, k=5, seed=0):
    """Cells assigned to k folds at random, separately within each domain."""
    rng = np.random.default_rng(seed)
    dom = np.array([c["dom"] for c in cells])
    f = np.zeros(len(cells), int)
    for d in np.unique(dom):
        idx = rng.permutation(np.nonzero(dom == d)[0])
        f[idx] = np.arange(len(idx)) % k
    return f


# ---------------------------------------------------------------- estimators
def mle_global(dD, dt):
    """MLE of a Wiener process with one drift: theta = sum dD / sum dt,
    sigma^2 = mean((dD - theta dt)^2 / dt)."""
    theta = dD.sum() / dt.sum()
    sigma2 = np.mean((dD - theta * dt) ** 2 / dt)
    return theta, sigma2


def ig_quantiles(a, theta, sigma2, q=QUANTILES):
    """Quantiles of the first passage time of a Wiener process with drift theta > 0 through a."""
    mean, shape = a / theta, a ** 2 / sigma2
    dist = invgauss(mu=mean / shape, scale=shape)  # scipy: mean = mu * scale, shape = scale
    return dist.ppf(q)


@dataclass
class GlobalModel:
    theta: float
    sigma2: float

    def predict(self, cell, landmark, efc_landmark):
        return ig_quantiles((landmark - SOH_EOL) / 100.0, self.theta, self.sigma2)


def fit_original(cells):
    """Variant A: increments of the interpolated SoH, one per row (the team's estimator)."""
    dD = np.concatenate([-np.diff(c["soh"]) / 100.0 for c in cells])
    dt = np.concatenate([np.diff(c["efc"]) for c in cells])
    ok = dt > 0
    return GlobalModel(*mle_global(dD[ok], dt[ok]))


def fit_global_cu(cells):
    """Variant B: the same estimator on increments between measured check-ups."""
    inc = [cu_increments(c["cu"]) for c in cells]
    return GlobalModel(*mle_global(np.concatenate([d for d, _ in inc]),
                                   np.concatenate([t for _, t in inc])))


@dataclass
class BayesModel:
    """Variant C: theta_c ~ N(mu, tau2) across cells; increments | theta_c ~ N(theta_c dt, sigma2 dt)."""
    mu: float
    tau2: float
    sigma2: float
    n_mc: int = 4000

    def posterior(self, cell, efc_landmark):
        dD, dt = cu_increments(cell["cu"], until=efc_landmark)
        prec = 1.0 / self.tau2 + dt.sum() / self.sigma2
        mean = (self.mu / self.tau2 + dD.sum() / self.sigma2) / prec
        return mean, 1.0 / prec, len(dt)

    def predict(self, cell, landmark, efc_landmark, seed=0):
        a = (landmark - SOH_EOL) / 100.0
        m, v, _ = self.posterior(cell, efc_landmark)
        rng = np.random.default_rng(seed)
        th = rng.normal(m, np.sqrt(v), 3 * self.n_mc)
        th = th[th > 1e-6][: self.n_mc]  # degradation must progress
        if len(th) < 100:
            th = np.full(self.n_mc, max(m, 1e-6))
        rul = rng.wald(a / th, a ** 2 / self.sigma2)  # IG(mean, shape) given theta
        return np.quantile(rul, QUANTILES)


def fit_bayes(cells):
    """Per-cell drifts on the training cells -> population prior (mu, tau2) and within-cell sigma2."""
    th, T, res, n = [], [], 0.0, 0
    for c in cells:
        dD, dt = cu_increments(c["cu"])
        if dt.sum() <= 0:
            continue
        t_c = dD.sum() / dt.sum()
        th.append(t_c)
        T.append(dt.sum())
        res += np.sum((dD - t_c * dt) ** 2 / dt)
        n += len(dt)
    th, T = np.array(th), np.array(T)
    sigma2 = res / max(n - len(th), 1)
    mu = th.mean()
    tau2 = max(th.var(ddof=1) - np.mean(sigma2 / T), 0.05 * th.var(ddof=1))  # method of moments
    return BayesModel(mu, tau2, sigma2)


@dataclass
class PowerTimeModel:
    """Variant D: D(t) = theta_c * t^b + sigma * B(t^b); prior theta_c ~ N(mu, tau2)."""
    b: float
    mu: float
    tau2: float
    sigma2: float
    n_mc: int = 4000

    def predict(self, cell, landmark, efc_landmark, seed=0):
        a = (landmark - SOH_EOL) / 100.0
        dD, dl = power_increments(cell["cu"], self.b, until=efc_landmark)
        prec = 1.0 / self.tau2 + dl.sum() / self.sigma2
        m = (self.mu / self.tau2 + dD.sum() / self.sigma2) / prec
        rng = np.random.default_rng(seed)
        th = rng.normal(m, np.sqrt(1.0 / prec), 3 * self.n_mc)
        th = th[th > 1e-9][: self.n_mc]
        if len(th) < 100:
            th = np.full(self.n_mc, max(m, 1e-9))
        tau = rng.wald(a / th, a ** 2 / self.sigma2)  # first passage in transformed time
        lam0 = efc_landmark ** self.b
        rul = (lam0 + tau) ** (1.0 / self.b) - efc_landmark  # back to EFC
        return np.quantile(rul, QUANTILES)


def power_increments(cu, b, until=np.inf):
    """Increments between check-ups on the time scale t^b (first interval kept: the power
    law is what models the fast early fade)."""
    cu = cu[cu[:, 0] <= until]
    lam = np.maximum(cu[:, 0], 1e-6) ** b
    dl, dD = np.diff(lam), -np.diff(cu[:, 1]) / 100.0
    keep = dl > 0
    return dD[keep], dl[keep]


def _power_stats(cells, b):
    th, L, res, n, logdl = [], [], 0.0, 0, 0.0
    for c in cells:
        dD, dl = power_increments(c["cu"], b)
        if dl.sum() <= 0:
            continue
        t_c = dD.sum() / dl.sum()
        th.append(t_c)
        L.append(dl.sum())
        res += np.sum((dD - t_c * dl) ** 2 / dl)
        n += len(dl)
        logdl += np.log(dl).sum()
    sigma2 = res / max(n - len(th), 1)
    loglik = -0.5 * (logdl + n * np.log(sigma2) + n)  # profile log-likelihood (theta_c, sigma2 out)
    return np.array(th), np.array(L), sigma2, loglik


def fit_power(cells, grid=np.round(np.arange(0.30, 1.21, 0.05), 2)):
    lls = [_power_stats(cells, b)[3] for b in grid]
    b = float(grid[int(np.argmax(lls))])
    th, L, sigma2, _ = _power_stats(cells, b)
    tau2 = max(th.var(ddof=1) - np.mean(sigma2 / L), 0.05 * th.var(ddof=1))
    return PowerTimeModel(b, th.mean(), tau2, sigma2)


# ---------------------------------------------------------------- evaluation
VARIANTS = {"A_original": fit_original, "B_global_cu": fit_global_cu, "C_bayes_cu": fit_bayes,
            "D_bayes_power": fit_power}


def evaluate(cells, pairs, fold, in_sample_original=True):
    out = []
    for name, fit in VARIANTS.items():
        for k in np.unique(fold):
            train = [c for j, c in enumerate(cells) if fold[j] != k]
            if name == "A_original" and in_sample_original:
                train = cells  # exactly as the original script: fitted on every cell
            model = fit(train)
            test = pairs[fold[pairs.i] == k]
            for r in test.itertuples():
                q05, q50, q95 = model.predict(cells[r.i], r.landmark, r.efc_landmark)
                out.append(dict(variant=name, cell=cells[r.i]["cell"], dom=cells[r.i]["dom"][7:10],
                                landmark=r.landmark, efc_landmark=r.efc_landmark, rul_true=r.rul_true,
                                q05=q05, median=q50, q95=q95))
    return pd.DataFrame(out)


def summarise(res):
    res = res.assign(abs_err=(res["median"] - res.rul_true).abs(),
                     ape=(res["median"] - res.rul_true).abs() / res.rul_true,
                     covered=(res.q05 <= res.rul_true) & (res.rul_true <= res.q95),
                     width=res.q95 - res.q05,
                   log_ratio=np.log(res["median"] / res.rul_true))
    g = res.groupby(["variant", "landmark"]).agg(
        n=("abs_err", "size"), mae=("abs_err", "mean"), median_ae=("abs_err", "median"),
        median_ape=("ape", "median"), coverage_90=("covered", "mean"), width_90=("width", "median"),
        bias_ratio=("log_ratio", lambda v: float(np.exp(np.median(v)))), true_median=("rul_true", "median"))
    tot = res.groupby("variant").agg(
        n=("abs_err", "size"), mae=("abs_err", "mean"), median_ae=("abs_err", "median"),
        median_ape=("ape", "median"), coverage_90=("covered", "mean"), width_90=("width", "median"),
        bias_ratio=("log_ratio", lambda v: float(np.exp(np.median(v)))), true_median=("rul_true", "median"))
    tot["landmark"] = "all"
    return pd.concat([g.reset_index(), tot.reset_index()], ignore_index=True)
