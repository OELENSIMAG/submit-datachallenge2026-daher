"""Submission entry point (repo root). Model: soh_hybrid, see docs/soh_hybrid.md.

VARIANT selects the trained model folder in models/:
  "soh_hybrid"          causal forecaster (default)
  "soh_hybrid_endhint"  also uses the largest requested target EFC (end-of-series hint)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.soh_hybrid.model import Model  # noqa: E402

VARIANT = "soh_hybrid"


def load_model():
    return Model(VARIANT)


def predict(model, history_df, target_efc):
    return model.predict(history_df, target_efc)
