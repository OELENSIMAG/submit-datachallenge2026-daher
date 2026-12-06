"""Build a self-contained submission folder (official format) from a trained model folder.
From the repo root:
    python -m src.soh_hybrid.package                                  # models/soh_hybrid -> submissions/soh_hybrid
    python -m src.soh_hybrid.package --model DIR --out DIR            # any trained folder
The folder holds submission.py, requirements.txt, the feature/reference modules, the weights
and the submission note; it imports nothing from the repo.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WEIGHTS = ["gbdt_0.txt", "gbdt_1.txt", "gbdt_2.txt", "library.npz", "meta.json"]

SUBMISSION = '''"""soh_hybrid - prévision du SoH futur (voir NOTE_SOUMISSION.md).

Prévision = SoH au dernier check-up - perte prédite par LightGBM (moyenne de 3 graines).
Tous les fichiers sont chargés depuis le dossier de ce fichier.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lightgbm as lgb  # noqa: E402
import soh_features as F  # noqa: E402
import soh_reference as R  # noqa: E402


class Model:
    def __init__(self):
        meta = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))
        self.names, self.end_hint = meta["names"], meta["end_hint"]
        self.boosters = [lgb.Booster(model_file=str(p)) for p in sorted(HERE.glob("gbdt_*.txt"))]
        lib = np.load(HERE / "library.npz")
        self.lib = R.Library(lib["Z"], lib["efc"].astype(float), lib["soh"].astype(float), lib["start"])

    def __deepcopy__(self, memo):
        return self  # aucun état propre à une cellule : tout est recalculé depuis l'historique


def load_model():
    return Model()


def predict(model, history_df, target_efc):
    t = np.asarray(target_efc, dtype=float).reshape(-1)
    if t.size == 0:
        return np.zeros(0)
    X = F.to_matrix(history_df)
    f, (s_k, e_k) = F.origin_features(X)
    E, S, _ = F.checkups(X)
    if not len(E):  # avant le premier check-up : ancre neutre (EFC 0, SoH 100 %)
        E, S = np.array([e_k]), np.array([s_k])
    z = np.array([f[k] for k in R.DESC])
    cols = [F.pair_matrix(f, model.names, t), model.lib.query(z, E, S, t)]
    if model.end_hint:
        cols.append(np.column_stack([np.full(len(t), t.max() - f["efc_o"]), np.full(len(t), t.max())]))
    M = np.hstack(cols).astype(np.float32)
    loss = np.mean([b.predict(M, num_threads=1) for b in model.boosters], axis=0)
    pred = s_k - loss
    pred = np.where(np.isfinite(pred), pred, s_k if np.isfinite(s_k) else 100.0)
    return np.clip(pred, 0.0, 105.0)
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "models/soh_hybrid")
    parser.add_argument("--out", type=Path, default=ROOT / "submissions/soh_hybrid")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in WEIGHTS:
        shutil.copy(args.model / name, out / name)
    shutil.copy(HERE / "features.py", out / "soh_features.py")
    shutil.copy(HERE / "reference.py", out / "soh_reference.py")
    (out / "submission.py").write_text(SUBMISSION, encoding="utf-8")
    (out / "requirements.txt").write_text("numpy\npandas\nlightgbm==4.5.0\n", encoding="utf-8")
    note = ROOT / "docs/NOTE_SOUMISSION.md"
    if note.exists():
        shutil.copy(note, out / "NOTE_SOUMISSION.md")
    print("submission folder ->", out, sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
