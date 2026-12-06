"""Train soh_hybrid. From the repo root:
    python -m src.soh_hybrid.train                 -> models/soh_hybrid
    python -m src.soh_hybrid.train --end-hint      -> models/soh_hybrid_endhint
    python -m src.soh_hybrid.train --exclude cells.txt --out DIR   (validation: hold cells out)
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features as F
from . import reference as R

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"

PARAMS = dict(objective="l1", learning_rate=0.04, num_leaves=31, min_data_in_leaf=20,
              feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
              n_estimators=300, max_bin=63, verbose=-1, n_jobs=4)
SEEDS, CAP, STRIDE = (0, 1, 2), 1500, 8
# Groupe écarté par la sélection de caractéristiques (session_work/results/07) :
# médianes d'usage sur toute la vie, capacité, C-rate, amplitude thermique.
DROPPED = ("cap", "crate", "t_span")


def keep(name):
    return not name.startswith(("e_", "m_")) and name not in DROPPED


def read_train():
    try:
        return pd.read_parquet(ROOT / "train.parquet")
    except OSError:  # certaines versions de pyarrow refusent ce fichier
        import polars
        return polars.read_parquet(ROOT / "train.parquet").to_pandas()


def build(train):
    """Paires origine-cible au pas du protocole d'évaluation, par cellule."""
    cells, names = [], None
    for _, x in train.sort_values(["cell_id", "point_index"]).groupby("cell_id", sort=False):
        X, soh = F.to_matrix(x), x["soh_pct"].to_numpy(float)
        efc, n, origins = X[:, 0], len(x), []
        for o in range(0, n, STRIDE):
            t = np.arange(o + STRIDE, n, STRIDE)
            t = t[efc[t] > efc[o]]
            if t.size:
                f, (anchor, _) = F.origin_features(X[:o + 1])
                names = names or [k for k in f if keep(k)]
                E, S, _ = F.checkups(X[:o + 1])
                origins.append((f, np.array([f[k] for k in R.DESC]), E, S, efc[t], anchor - soh[t]))
        z = F.origin_features(X[:200])[0]
        cells.append(dict(z=np.array([z[k] for k in R.DESC]), efc=efc, soh=soh, origins=origins))
    return cells, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-hint", action="store_true",
                        help="utilise le dernier EFC cible (fin de série) comme caractéristique")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exclude", type=Path, help="fichier de cell_id à écarter (validation)")
    args = parser.parse_args()
    args.out = args.out or MODELS / ("soh_hybrid_endhint" if args.end_hint else "soh_hybrid")
    train = read_train()
    if args.exclude:
        train = train[~train["cell_id"].isin(args.exclude.read_text().split())]
    cells, names = build(train)
    lib = R.Library.build([c["z"] for c in cells], [(c["efc"], c["soh"]) for c in cells])
    rng, Xs, ys, ws = np.random.default_rng(0), [], [], []
    for i, c in enumerate(cells):
        allowed = np.ones(len(cells), bool)
        allowed[i] = False  # voisins hors cellule courante, comme à l'inférence
        rows, y = [], []
        for f, z, E, S, t, loss in c["origins"]:
            cols = [F.pair_matrix(f, names, t), lib.query(z, E, S, t, allowed)]
            if args.end_hint:
                cols.append(np.column_stack([np.full(len(t), t.max() - f["efc_o"]), np.full(len(t), t.max())]))
            rows.append(np.hstack(cols))
            y.append(loss)
        if not rows:
            continue
        rows, y = np.vstack(rows), np.concatenate(y)
        keep = np.arange(len(y)) if len(y) <= CAP else rng.choice(len(y), CAP, replace=False)
        Xs.append(rows[keep].astype(np.float32))
        ys.append(y[keep])
        ws.append(np.full(len(keep), len(cells) / len(keep)))  # même poids par cellule (MAE macro)
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("gbdt_*.txt"):
        old.unlink()
    for seed in SEEDS:
        model = lgb.LGBMRegressor(**PARAMS, seed=seed).fit(X, y, sample_weight=w)
        model.booster_.save_model(str(args.out / f"gbdt_{seed}.txt"))
    np.savez_compressed(args.out / "library.npz", **lib.arrays())
    meta = dict(names=names, end_hint=args.end_hint, n_cells=len(cells), n_pairs=len(y))
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(cells)} cellules, {len(y)} paires, {X.shape[1]} caractéristiques -> {args.out}")


if __name__ == "__main__":
    main()
