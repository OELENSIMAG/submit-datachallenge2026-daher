"""Hybrid RUL: LightGBM forecast as the mean path + Brownian-motion uncertainty around it.

Framework (team note, docs/notes/IMG_1663_confidence_note.jpg):
    SoH_true(De) = s_hat(De) + eps,   eps ~ N(0, sigma^2(De)),   De = target EFC - origin EFC
    S(De) = P(RUL > De) = P(SoH_true(De) > 80) = Phi((s_hat(De) - 80) / sigma(De))
    RUL at confidence 1 - alpha:  s_hat(De) - 80 = z_{1-alpha} sigma(De)

The Brownian model gives sigma(De) its form. If the error is an initial offset + a Brownian
motion + a drift error,  eps(De) = s0 Z0 + sqrt(w) B(De) + sqrt(kappa) De Z1,  then
    sigma^2(De) = s0^2 + w De + kappa De^2
(the team's guess sigma = a + b De is the special case w = 0, a = s0, b = sqrt(kappa) with full
correlation). Variants evaluated on the 378 landmark pairs of the RUL study:
    H0  LightGBM point     : RUL = first De where s_hat <= 80 (no interval)
    H1  note, linear sigma : Phi with sigma = a + b De
    H2  note, Brownian sigma
    H3  Brownian paths     : first passage of s_hat + eps(De) below 80 (Monte Carlo)
    H4  H2 with the empirical law of the standardised errors instead of Phi (heavy tails)
sigma(De) is fitted on the cross-validation errors of the OTHER folds (never on the test cells).

From the repo root:
    python -m src.rul.hybrid folds --models DIR       # writes DIR/fold{k}.txt (cells of each fold)
    for k in 0 1 2 3 4; do python -m src.soh_hybrid.train --exclude DIR/fold$k.txt --out DIR/model_f$k; done
    python -m src.rul.hybrid predict --models DIR     # CV residuals + landmark forecast curves
    python -m src.rul.hybrid evaluate                  # sigma fit, survival, RUL, tables, figures
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .wiener import SOH_EOL, build_cells, crossing_efc, folds, landmark_pairs, read_train

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/rul_hybrid"
GRID = np.arange(2.0, 6002.0, 4.0)  # horizons De (EFC) for the landmark curves
FEATURES = json.loads((ROOT / "schema.json").read_text(encoding="utf-8-sig"))["features"]


# ---------------------------------------------------------------- stage 1: predictions
def load_model(folder):
    import lightgbm as lgb
    from src.soh_hybrid import reference as R
    from src.soh_hybrid.model import Model
    m = Model.__new__(Model)
    meta = json.loads((folder / "meta.json").read_text())
    m.names, m.end_hint = meta["names"], meta["end_hint"]
    m.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob("gbdt_*.txt"))]
    lib = np.load(folder / "library.npz")
    m.lib = R.Library(lib["Z"], lib["efc"].astype(float), lib["soh"].astype(float), lib["start"])
    return m


def predict_stage(models_dir):
    df = read_train()
    cells = build_cells(df)
    fold = folds(cells)
    rows = {c: x.sort_values("EFC") for c, x in df.groupby("cell_id")}
    pairs = landmark_pairs(cells)
    resid, curves = [], {}
    for k in range(5):
        m = load_model(models_dir / f"model_f{k}")
        for i in np.nonzero(fold == k)[0]:
            c = cells[i]
            x = rows[c["cell"]][FEATURES].reset_index(drop=True)
            efc, soh = c["efc"], c["soh"]
            for o in range(0, len(x), 8):  # evaluator pairs -> errors by horizon
                t = np.arange(o + 8, len(x), 8)
                t = t[efc[t] > efc[o]]
                if t.size:
                    p = m.predict(x.iloc[:o + 1], efc[t])
                    resid.append(pd.DataFrame(dict(cell=c["cell"], fold=k, h=efc[t] - efc[o],
                                                   err=soh[t] - p)))
            for r in pairs[pairs.i == i].itertuples():  # forecast curve from each landmark
                o = int(np.searchsorted(efc, r.efc_landmark))
                o = min(o, len(efc) - 1)
                curves[f"{c['cell']}|{r.landmark}"] = m.predict(x.iloc[:o + 1], efc[o] + GRID)
                curves[f"{c['cell']}|{r.landmark}|origin"] = np.array([efc[o]])
        print("fold", k, "done", flush=True)
    EXP.mkdir(parents=True, exist_ok=True)
    pd.concat(resid).to_parquet(EXP / "cv_residuals.parquet", index=False)
    np.savez_compressed(EXP / "landmark_curves.npz", **curves)


# ---------------------------------------------------------------- stage 2: sigma(De)
def binned(res, edges=np.r_[0, np.geomspace(10, 5000, 18)]):
    """Per horizon bin: mean error, RMS error (each cell weighs the same), number of cells."""
    res = res.assign(bin=pd.cut(res.h, edges))
    per_cell = res.groupby(["bin", "cell"], observed=True).err.agg(
        m="mean", ms=lambda e: np.mean(e ** 2), n="size").reset_index()
    g = per_cell.groupby("bin", observed=True).agg(mean=("m", "mean"), ms=("ms", "mean"),
                                                   cells=("cell", "nunique"))
    g["h"] = [b.mid for b in g.index]
    return g[g.cells >= 5]


def fit_sigma(res):
    """Brownian: sigma^2 = s0^2 + w h + kappa h^2 (non-negative LS on binned MSE);
    linear (team note): sigma = a + b h (non-negative LS on binned RMS)."""
    g = binned(res)
    wts = np.sqrt(g.cells.to_numpy())
    A = np.column_stack([np.ones(len(g)), g.h, g.h ** 2]) * wts[:, None] / g.ms.to_numpy()[:, None]
    brown, _ = optimize.nnls(A, wts)  # relative LS: fit ms with relative errors
    B = np.column_stack([np.ones(len(g)), g.h]) * wts[:, None] / np.sqrt(g.ms.to_numpy())[:, None]
    lin, _ = optimize.nnls(B, wts)
    return dict(s0_2=brown[0], w=brown[1], kappa=brown[2], a=lin[0], b=lin[1])


def sigma_brown(p, h):
    return np.sqrt(p["s0_2"] + p["w"] * h + p["kappa"] * h ** 2)


def sigma_lin(p, h):
    return p["a"] + p["b"] * h


# ---------------------------------------------------------------- stage 3: survival and RUL
def rul_quantiles_from_survival(S, q=(0.05, 0.5, 0.95)):
    """S on GRID (made non-increasing: SoH does not recover). Quantile p = first De with S <= 1-p."""
    S = np.minimum.accumulate(S)
    out = []
    for p in q:
        idx = np.nonzero(S <= 1 - p)[0]
        out.append(GRID[idx[0]] if idx.size else GRID[-1])
    return np.array(out), S


def brownian_paths(s_hat, p, n=1000, seed=0):
    """First passage below 80 of s_hat + s0 Z0 + sqrt(w) B(De) + sqrt(kappa) De Z1."""
    rng = np.random.default_rng(seed)
    step = np.diff(np.r_[0.0, GRID])
    B = np.cumsum(rng.normal(0.0, 1.0, (n, len(GRID))) * np.sqrt(step), axis=1)
    noise = (np.sqrt(p["s0_2"]) * rng.normal(size=(n, 1)) + np.sqrt(p["w"]) * B
             + np.sqrt(p["kappa"]) * GRID * rng.normal(size=(n, 1)))
    below = (s_hat + noise) <= SOH_EOL
    first = np.where(below.any(axis=1), GRID[np.argmax(below, axis=1)], GRID[-1])
    return np.quantile(first, (0.05, 0.5, 0.95)), first


def evaluate_stage():
    res = pd.read_parquet(EXP / "cv_residuals.parquet")
    curves = np.load(EXP / "landmark_curves.npz")
    cells = build_cells(read_train())
    fold = folds(cells)
    pairs = landmark_pairs(cells)
    params, zs = {}, {}
    for k in range(5):
        train = res[res.fold != k]
        params[k] = fit_sigma(train)
        zs[k] = np.sort((train.err / sigma_brown(params[k], train.h)).to_numpy())
    out = []
    for r in pairs.itertuples():
        c = cells[r.i]
        k = int(fold[r.i])
        p = params[k]
        s_hat = curves[f"{c['cell']}|{r.landmark}"]
        shift = curves[f"{c['cell']}|{r.landmark}|origin"][0] - r.efc_landmark  # origin row vs landmark
        rows = dict(cell=c["cell"], landmark=r.landmark, rul_true=r.rul_true)
        cross = np.nonzero(s_hat <= SOH_EOL)[0]
        point = (GRID[cross[0]] if cross.size else GRID[-1]) + shift
        out.append(dict(rows, variant="H0_lgbm_point", q05=np.nan, median=point, q95=np.nan))
        for name, sig in [("H1_note_linear_sigma", sigma_lin(p, GRID)),
                          ("H2_note_brownian_sigma", sigma_brown(p, GRID))]:
            q, _ = rul_quantiles_from_survival(stats.norm.cdf((s_hat - SOH_EOL) / np.maximum(sig, 1e-6)))
            out.append(dict(rows, variant=name, q05=q[0] + shift, median=q[1] + shift, q95=q[2] + shift))
        q, _ = brownian_paths(s_hat, p, seed=r.Index)
        out.append(dict(rows, variant="H3_brownian_paths", q05=q[0] + shift, median=q[1] + shift,
                        q95=q[2] + shift))
        z = zs[k]  # empirical CDF of standardised errors: P(err > -(s_hat-80)) = P(z > (80-s_hat)/sigma)
        thr = (SOH_EOL - s_hat) / sigma_brown(p, GRID)
        S = 1 - np.searchsorted(z, thr, side="right") / len(z)
        q, _ = rul_quantiles_from_survival(S)
        out.append(dict(rows, variant="H4_brownian_sigma_empirical_tails", q05=q[0] + shift,
                        median=q[1] + shift, q95=q[2] + shift))
    out = pd.DataFrame(out)
    wiener = pd.read_csv(ROOT / "experiments/rul/landmark_predictions.csv")
    wiener = wiener[wiener.variant.isin(["A_original", "C_bayes_cu"])]
    allres = pd.concat([wiener[out.columns], out], ignore_index=True)
    allres.to_csv(EXP / "landmark_predictions.csv", index=False)
    summ = summarise(allres)
    summ.round(4).to_csv(EXP / "summary.csv", index=False)
    (EXP / "sigma_params_by_fold.json").write_text(json.dumps(
        {k: {a: float(b) for a, b in v.items()} for k, v in params.items()}, indent=1))
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    return res, params, allres, summ, cells, curves, pairs, fold


def summarise(r):
    r = r.assign(abs_err=(r["median"] - r.rul_true).abs(),
                 covered=(r.q05 <= r.rul_true) & (r.rul_true <= r.q95),
                 log_ratio=np.log(np.maximum(r["median"], 1) / r.rul_true),
                 width=r.q95 - r.q05)
    r["ape"] = r.abs_err / r.rul_true
    agg = dict(n=("abs_err", "size"), mae=("abs_err", "mean"), median_ae=("abs_err", "median"),
               median_ape=("ape", "median"), coverage_90=("covered", "mean"),
               width_90=("width", "median"),
               bias_ratio=("log_ratio", lambda v: float(np.exp(np.median(v)))))
    by = r.groupby(["variant", "landmark"]).agg(**agg).reset_index()
    tot = r.groupby("variant").agg(**agg).reset_index().assign(landmark="all")
    s = pd.concat([by, tot], ignore_index=True)
    s.loc[s.variant == "H0_lgbm_point", ["coverage_90", "width_90"]] = np.nan
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["folds", "predict", "evaluate"])
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    if args.stage == "folds":
        cells = build_cells(read_train())
        f = folds(cells)
        args.models.mkdir(parents=True, exist_ok=True)
        for k in range(5):
            (args.models / f"fold{k}.txt").write_text("\n".join(c["cell"] for c, fk in zip(cells, f) if fk == k))
    elif args.stage == "predict":
        predict_stage(args.models)
    else:
        from .hybrid_figures import make_all
        make_all(*evaluate_stage())


if __name__ == "__main__":
    main()
