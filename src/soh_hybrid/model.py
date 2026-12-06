"""soh_hybrid inference: SoH at last check-up minus a loss predicted by LightGBM."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import features as F
from . import reference as R

MODELS = Path(__file__).resolve().parents[2] / "models"


class Model:
    def __init__(self, variant="soh_hybrid"):
        folder = MODELS / variant
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.names, self.end_hint = meta["names"], meta["end_hint"]
        self.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob("gbdt_*.txt"))]
        lib = np.load(folder / "library.npz")
        self.lib = R.Library(lib["Z"], lib["efc"].astype(float), lib["soh"].astype(float), lib["start"])

    def __deepcopy__(self, memo):
        return self  # no per-cell state: everything is recomputed from the history

    def matrix(self, X, target_efc):
        f, anchor = F.origin_features(X)
        t = np.asarray(target_efc, dtype=float)
        E, S, _ = F.checkups(X)
        if not len(E):
            E, S = np.array([anchor[1]]), np.array([anchor[0]])
        z = np.array([f[k] for k in R.DESC])
        cols = [F.pair_matrix(f, self.names, t), self.lib.query(z, E, S, t)]
        if self.end_hint:
            end = t.max() if t.size else f["efc_o"]
            cols.append(np.column_stack([np.full(len(t), end - f["efc_o"]), np.full(len(t), end)]))
        return np.hstack(cols).astype(np.float32), anchor[0]

    def predict(self, history_df, target_efc):
        M, anchor = self.matrix(F.to_matrix(history_df), target_efc)
        if not len(M):
            return np.zeros(0)
        loss = np.mean([b.predict(M, num_threads=1) for b in self.boosters], axis=0)
        return np.clip(anchor - loss, 0.0, 105.0)
