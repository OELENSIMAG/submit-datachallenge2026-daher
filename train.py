"""Script principal d'entraînement de bout en bout — Daher AeroHealth (`soh_hybrid` + RUL).

Étapes exécutées par défaut (`python train.py`, nécessite `train.parquet` à la racine) :
  1. Extraction des 63 caractéristiques causales et construction de la bibliothèque de courbes
     de référence sur les cellules d'entraînement (`src/soh_hybrid/features.py` & `reference.py`).
  2. Entraînement des 3 modèles LightGBM (objectif L1, graines 0, 1, 2, pondération macro-cellule)
     et sauvegarde dans `models/soh_hybrid/` (`src/soh_hybrid/train.py`).
  3. Packaging automatique du dossier de soumission autonome `submissions/soh_hybrid/`
     (`src/soh_hybrid/package.py`).

Option `--calibrate-rul` :
  4. Validation croisée à 5 plis par cellule, calcul des résidus hors-échantillon et calibration
     par NNLS + Maximum de Vraisemblance de l'incertitude à double horloge Check-Up et des lois
     à queues lourdes Student-t / Laplace Asymétrique (`app/residual_choice_a_params.json`).

Exemples :
    python train.py
    python train.py --calibrate-rul
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 72}\n▶ {title}\n{'=' * 72}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne soh_hybrid et prépare la soumission.")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "train.parquet",
        help="Chemin vers train.parquet (défaut : ./train.parquet)",
    )
    parser.add_argument(
        "--calibrate-rul",
        action="store_true",
        help="Exécute aussi la validation croisée 5 plis et recalibre les paramètres RUL (Student-t / Laplace).",
    )
    args = parser.parse_args()

    target_pq = ROOT / "train.parquet"
    copied_temp = False
    if not target_pq.exists():
        if args.data.exists():
            shutil.copy(args.data, target_pq)
            copied_temp = True
        else:
            sys.exit(
                "❌ Fichier `train.parquet` introuvable. Placez `train.parquet` à la racine du dépôt "
                "ou passez `--data /chemin/vers/train.parquet`."
            )

    try:
        py = sys.executable
        run_step(
            [py, "-m", "src.soh_hybrid.train"],
            "Étape 1/2 — Entraînement du modèle hybride SoH (LightGBM 3 graines + bibliothèque KNN)",
        )
        run_step(
            [py, "-m", "src.soh_hybrid.package"],
            "Étape 2/2 — Packaging de la soumission autonome dans submissions/soh_hybrid/",
        )

        if args.calibrate_rul:
            folds_dir = ROOT / "experiments" / "cv_models"
            run_step(
                [py, "-m", "src.rul.hybrid", "folds", "--models", str(folds_dir)],
                "Calibration RUL (1/4) — Découpage validation croisée 5 plis par cellule",
            )
            for k in range(5):
                run_step(
                    [
                        py,
                        "-m",
                        "src.soh_hybrid.train",
                        "--exclude",
                        str(folds_dir / f"fold{k}.txt"),
                        "--out",
                        str(folds_dir / f"model_f{k}"),
                    ],
                    f"Calibration RUL (2/4) — Entraînement hors-échantillon pli {k}/4",
                )
            run_step(
                [py, "-m", "src.rul.hybrid", "predict", "--models", str(folds_dir)],
                "Calibration RUL (3/4) — Génération des résidus hors-échantillon (CV)",
            )
            run_step(
                [py, "-m", "src.rul.residual_choice_a"],
                "Calibration RUL (4/4) — Ajustement double horloge Check-Up & Student-t / Laplace (MLE)",
            )
            gen_params = ROOT / "experiments" / "rul_hybrid" / "residual_choice_a_params.json"
            if gen_params.exists():
                shutil.copy(gen_params, ROOT / "app" / "residual_choice_a_params.json")

        print("\n✅ Entraînement et packaging terminés avec succès !")
    finally:
        if copied_temp and target_pq.exists():
            target_pq.unlink()


if __name__ == "__main__":
    main()
