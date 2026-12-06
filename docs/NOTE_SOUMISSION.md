# Note de soumission : `soh_hybrid` (LightGBM + courbes de référence)

## En bref

| | |
|---|---|
| Modèle | SoH au dernier check-up − perte prédite par LightGBM (moyenne de 3 graines) |
| Validation croisée 5 plis par cellule | **MAE macro cellule 2,64 pts** (baseline GRU fournie : 4,70 ; `mean_rate` : 26,49) |
| Évaluateur officiel, 27 cellules jamais vues | **2,467 pts** (Python 3.14, environnement neuf, `evaluate_submissions.py`) |
| Temps de prédiction | ≈ 25 s pour 27 cellules (CPU, 1 thread par booster) |
| Dépendances | `numpy`, `pandas`, `lightgbm==4.5.0` (roue `py3-none`, installée et testée sous Python 3.14) |

## Méthode

1. **Ancre et perte.** À l'origine, le dernier check-up (EFC, SoH) est connu exactement. Le
   modèle prédit la perte de SoH entre ce check-up et l'EFC cible ; la prévision est
   `SoH_dernier_CU − perte`. Avant le premier check-up, l'ancre est (EFC 0, SoH 100 %).
2. **Caractéristiques causales (63)**, calculées uniquement sur l'historique jusqu'à l'origine :
   historique des check-ups (nombre, pentes de vieillissement sur 1/2/4 intervalles, accélération,
   espacement), extrapolations linéaires, usage récent (médianes sur 24 lignes : durée, courant,
   tension, température, SoC, repos), dérive du vieillissement (durée/courant/écart de tension
   récents rapportés au début de vie et au dernier CU), stress par cycle (heures chaudes, froides,
   SoC élevé, fort C-rate par EFC), indicateurs physiques (SEI, plating, sensibilité thermique,
   efficacité coulombique), horizon.
3. **Courbes de référence.** Les 5 cellules d'entraînement à l'usage de début de vie le plus proche
   fournissent leur perte de SoH sur le même intervalle d'EFC (pondérée par la similarité et par
   l'accord avec les check-ups observés). À l'entraînement, une cellule n'est jamais sa propre voisine.
4. **Apprentissage.** Paires origine/cible tirées comme l'évaluateur (pas de 8 lignes), au plus
   1 500 par cellule, **même poids total par cellule** (comme la MAE macro), objectif L1
   (médiane conditionnelle), 300 arbres, taux 0,04, 31 feuilles, 20 exemples minimum par feuille.

## Étapes d'entraînement (dépôt, branche `lightgbm-soh-hybrid`)

```bash
# train.parquet à la racine du dépôt
python -m src.soh_hybrid.train        # entraîne sur les 131 cellules -> models/soh_hybrid
python -m src.soh_hybrid.package      # construit ce dossier -> submissions/soh_hybrid
```

## Rôle des fichiers de ce dossier

| Fichier | Rôle |
|---|---|
| `submission.py` | `load_model()` et `predict()` ; charge tout depuis son propre dossier |
| `soh_features.py` | caractéristiques causales (identiques à l'entraînement) |
| `soh_reference.py` | bibliothèque de courbes de référence (plus proches voisins) |
| `gbdt_0.txt`, `gbdt_1.txt`, `gbdt_2.txt` | les 3 modèles LightGBM (graines 0, 1, 2) |
| `library.npz` | courbes SoH et signatures d'usage des 131 cellules d'entraînement |
| `meta.json` | liste ordonnée des caractéristiques |
| `requirements.txt` | dépendances d'inférence |

`load_model()` ne garde aucun état propre à une cellule (`deepcopy` renvoie le même objet) :
chaque appel recalcule tout depuis l'historique reçu.

## Résultats de validation

Validation croisée à 5 plis **par cellule** (cellules entières en test), stratifiée par domaine.

| Étape | MAE macro (pts) |
|---|---|
| Baseline `mean_rate` | 26,49 |
| Garder la valeur du dernier check-up | 11,07 |
| Baseline GRU, réentraînée par pli | 4,70 |
| Première version (69 caractéristiques) | 2,81 |
| + réglage des hyperparamètres (3 graines) | 2,69 |
| + sélection de groupes de caractéristiques | 2,64 |
| + grille 3 × 4 (180 entraînements), retenu : 31 feuilles, 20 min/feuille | 2,637 |

Par domaine (pli 0, évaluateur officiel) : b34 2,40 · d18 4,41 · e30 1,30.
**Transfert vers un corpus inconnu** (entraîner sur 2 domaines, tester le 3e ; mesuré avant la sélection de caractéristiques) : 4,8 à 6,7 pts.
Attendez-vous donc à une erreur plus élevée si le test contient un corpus absent du train.

## Analyses complémentaires (documentation complète dans le dépôt)

- **Où se trouve l'erreur.** Elle croît avec l'horizon (≈ 1 pt à 0–50 EFC, ≈ 5 pts au-delà de
  800 EFC) et se concentre sur quelques cellules à « genou » (effondrement soudain de capacité
  sans signe avant-coureur dans l'historique) : 12 cellules sur 131 portent 27 % de l'erreur.
- **Événements rares (théorie des valeurs extrêmes).** Fin de vie (SoH ≤ 80 %) : loi de Weibull,
  10 % des cellules avant ≈ 104 EFC. Chutes soudaines entre check-ups : queue lourde (Pareto
  généralisée, ξ = +0,47). Pire erreur optimiste par cellule (GEV) : > 29 pts pour 1 cellule sur
  20. Toutes ces estimations sont validées hors échantillon ; une loi normale sous-estime ces
  risques d'un facteur 7 à plus de 1 000.
- **Choix volontaire.** Nous n'utilisons pas l'EFC cible maximal de la requête comme
  caractéristique : il révèle la fin de la série de test (gain de 0,25 à 0,35 pt en validation), mais
  serait inconnu en usage réel.
- Méthode, mathématiques et figures : `docs/soh_hybrid.md`, `docs/soh_hybrid_maths.pdf`,
  `docs/figures/` (dont les prévisions sur 27 cellules jamais vues dans `docs/figures/predictions/`).

## Vérifier localement

```bash
python evaluate_submissions.py --data-dir DOSSIER_VALIDATION --submissions submissions
```
`DOSSIER_VALIDATION` contient `test.parquet` (cellules tenues à l'écart, colonnes du train) et
`schema.json`.
