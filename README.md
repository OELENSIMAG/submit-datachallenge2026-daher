# Daher AeroHealth — Prédiction Hybride du SoH & RUL Aéronautique Certifiée

**Data Challenge Daher 2026** — *Équipe d'étudiants en 3e année à Grenoble INP – Ensimag (doubles cursus Ingénieur × Master IA & Master MSIAM).*

Ce dépôt regroupe :
1. **Notre modèle de soumission officielle (`soh_hybrid`)** conforme au protocole d'évaluation en aveugle (`load_model()` / `predict()`), combinant caractéristiques physiques causales, bibliothèque de cellules jumelles de référence et gradient boosting LightGBM.
2. **Notre couche de fiabilité aéronautique (Du SoH à la RUL certifiée)** modélisant l'incertitude à double horloge (ancienneté du dernier Check-Up + horizon futur) et les résidus à queues lourdes (*Student-$t$* & *Laplace Asymétrique*) pour produire un tunnel de confiance $[5\,\%, 95\,\%]$, une RUL garantie à $95\,\%$ et un critère décisionnel **Go / No-Go** avant vol.
3. **Le cockpit interactif Streamlit (`app/app_aerohealth.py`)** permettant aux ingénieurs métier d'inspecter une batterie, simuler l'apport d'un Check-Up de maintenance et superviser une flotte.

---

## Synthèse des performances

| Tâche évaluée | Méthode | Résultat hors-échantillon |
|---|---|---|
| **Prévision SoH** (27 cellules jamais vues, évaluateur officiel) | **`soh_hybrid` (LightGBM + 5 cellules jumelles)** | **MAE macro = 2,467 pts** (~25 s CPU) |
| **Prévision SoH** (Validation croisée 5 plis, 131 cellules) | **`soh_hybrid`** *(vs GRU baseline : 4,70 pts ; `mean_rate` : 26,49 pts)* | **MAE macro = 2,637 pts** |
| **Estimation RUL** (378 prédictions hors-échantillon, seuil 80 %) | **`soh_hybrid` + Double horloge Check-Up + Queues lourdes** *(vs Wiener : 151–194 EFC)* | **Erreur médiane = 43 EFC (15 %)** • **Couverture borne 95 % = 94,3 %** |

---

## Structure du dépôt

```text
.
├── submission.py                  # Point d'entrée officiel à la racine (load_model & predict)
├── train.py                       # Script principal d'entraînement de bout en bout (SoH + packaging + calibration RUL)
├── requirements.txt               # Dépendances d'inférence légères validées Python 3.11–3.14 (numpy, pandas, lightgbm==4.5.0)
├── run_app.sh                     # Script 1-commande pour lancer le cockpit interactif Streamlit
├── evaluate_submissions.py        # Évaluateur officiel du challenge
├── evaluate_future_soh.py         # Worker d'évaluation séquentielle
├── schema.json                    # Schéma des 27 caractéristiques d'entrée
│
├── app/                           # Cockpit interactif Streamlit "Daher AeroHealth"
│   ├── app_aerohealth.py          # Application principale (4 onglets : Go/No-Go, Physique & Jumelles, Résidus, Flotte)
│   ├── requirements-app.txt       # Dépendances complètes de l'interface (streamlit, plotly, scipy, pyarrow, ...)
│   ├── residual_choice_a_params.json  # Paramètres calibrés (double horloge + Student-t / Laplace)
│   ├── demo_cells.parquet         # 18 cellules représentatives pré-embarquées (démo immédiate sans train.parquet)
│   ├── fleet_metadata.json        # Métadonnées et centiles de stress physique sur les 131 cellules
│   └── figures/                   # Visuels méthodologiques (hypothèse Normale vs queues lourdes)
│
├── submissions/
│   └── soh_hybrid/                # Dossier de soumission autonome packagé (poids + code + NOTE_SOUMISSION.md)
│
├── models/
│   └── soh_hybrid/                # Modèles LightGBM (3 graines) et bibliothèque de courbes de référence
│
├── src/                           # Code source complet de recherche et d'entraînement
│   ├── soh_hybrid/                # Caractéristiques causales (63), KNN courbes de référence, entraînement & packaging
│   ├── rul/                       # Modélisation résidus (Choix A), loi de survie S(Δe), benchmark Wiener & hybride
│   └── analysis/                  # Théorie des valeurs extrêmes (EVT) et génération des figures
│
└── docs/                          # Documentation mathématique et support de présentation
    ├── NOTE_SOUMISSION.md
    ├── slides_soh_vers_rul_aeronautique.pdf
    ├── soh_hybrid_maths.pdf
    ├── modelisation_residu_choix_A.md
    └── rul_hybrid.pdf
```

> **Note importante pour le serveur d'évaluation :** le fichier `requirements.txt` à la racine contient volontairement **uniquement** les dépendances minimales du modèle (`numpy`, `pandas`, `lightgbm==4.5.0`) afin de garantir une installation instantanée avec `pip install --only-binary=:all:` sous Python 3.11 à 3.14. Les dépendances graphiques de l'interface web sont isolées dans `app/requirements-app.txt`.

---

## 1. Lancer l'interface interactive Streamlit (*Daher AeroHealth*)

L'application fonctionne **immédiatement après `git clone`** grâce aux 18 cellules représentatives embarquées dans `app/demo_cells.parquet`. Si vous copiez également le fichier `train.parquet` des organisateurs à la racine du dépôt, l'interface débloque automatiquement l'intégralité des **131 cellules** (et permet aussi d'importer n'importe quel fichier `.parquet` ou `.csv` via le menu latéral).

### Option A — Lancement automatique en une commande (macOS / Linux)
```bash
chmod +x run_app.sh
./run_app.sh
```
*(Ce script crée automatiquement un environnement virtuel dédié `.venv-app`, installe `app/requirements-app.txt` au premier lancement, puis ouvre l'interface dans le navigateur sur `http://localhost:8501`.)*

### Option B — Lancement manuel (macOS / Linux / Windows)
```bash
python3 -m venv .venv-app
source .venv-app/bin/activate        # Sous Windows : .venv-app\Scripts\activate
pip install -r app/requirements-app.txt
streamlit run app/app_aerohealth.py
```

### Fonctionnalités clés à explorer dans l'interface
- **Onglet 1 (Trajectoire, Bandes & Décision *Go / No-Go*)** : déplacez le curseur `EFC₀` dans la vie d'une batterie, fixez la durée de mission $\Delta e_{\text{vol}}$ et le seuil de sécurité ($95\,\%$), et activez le bouton **« Simuler un Check-Up effectué aujourd'hui ($u_0 \to 0$) »** pour visualiser les cycles certifiés regagnés sans remplacer la batterie.
- **Onglet 2 (Diagnostic Physique & Cellules Jumelles)** : radar des 6 facteurs de stress physique vécus en vol et visualisation des 5 batteries historiques de référence utilisées par le modèle.
- **Onglet 3 (Du Gaussien Naïf aux Queues Lourdes)** : comparaison expérimentale entre l'hypothèse Normale initiale et la modélisation Student-$t$ / Laplace Asymétrique.
- **Onglet 4 (Supervision Flotte)** : priorisation automatique d'une flotte d'avions en **🟢 GO**, **🟠 NO-GO → Check-Up suffit** et **🔴 NO-GO → Remplacement**.

---

## 2. Utiliser et évaluer le modèle de soumission (`submission.py`)

### Appel direct en Python
```python
import pandas as pd
import submission

model = submission.load_model()

# history_df : DataFrame chronologique contenant les 27 colonnes de schema.json jusqu'à l'instant présent
# target_efc : liste ou vecteur numpy des cycles futurs (EFC absolus) à prédire
y_pred_soh = submission.predict(model, history_df, target_efc=[300.0, 400.0, 500.0])
```

### Évaluation avec le protocole officiel `evaluate_submissions.py`
Si vous disposez d'un dossier de validation `DOSSIER_VALIDATION` contenant un fichier `test.parquet` et `schema.json` :
```bash
python3 evaluate_submissions.py --data-dir DOSSIER_VALIDATION --submissions submissions
```

---

## 3. Comment le modèle est entraîné & Script de ré-entraînement (`train.py`)

### Méthodologie d'entraînement
1. **Ancre causale et cible de perte (`src/soh_hybrid/features.py`)** : à chaque instant d'origine $o$, seul le dernier Check-Up passé $(\text{EFC}_{\text{last\_cu}}, \text{SoH}_{\text{last\_cu}})$ est connu exactement (avant le 1er Check-Up : ancre $(0, 100\,\%)$). Le modèle apprend à prédire la **perte de SoH** entre ce Check-Up et l'EFC cible, à partir de **63 caractéristiques strictement causales** (pentes inter-CU, dérives de tension/courant, indicateurs physiques SEI, *lithium plating*, efficacité coulombique, exposition thermique).
2. **Bibliothèque de cellules jumelles (`src/soh_hybrid/reference.py`)** : les 5 cellules d'entraînement ayant la signature d'usage début-de-vie la plus proche fournissent leur trajectoire de référence. *Durant l'entraînement, chaque cellule est explicitement exclue de ses propres voisines pour éviter toute fuite d'information.*
3. **Apprentissage LightGBM pondéré macro-cellule (`src/soh_hybrid/train.py`)** : paires origine/cible tirées au pas du protocole d'évaluation (jusqu'à 1 500 paires par cellule), **poids total identique par cellule** (aligné sur la métrique officielle $\text{MAE}_{\text{macro}}$), perte L1 (médiane conditionnelle), moyenne de 3 graines aléatoires (`gbdt_0.txt`, `gbdt_1.txt`, `gbdt_2.txt`).
4. **Calibration probabiliste de la RUL (`src/rul/residual_choice_a.py`)** : sur les résidus hors-échantillon de validation croisée à 5 plis par cellule (`2 131 430` paires), ajustement de l'échelle d'incertitude à double horloge $\sigma(o,\Delta e) = a + b_1(\text{EFC}_0 - \text{EFC}_{\text{last\_cu}}) + b_2\Delta e$ (`NNLS`) et des lois à queues lourdes *Student-$t$* et *Laplace Asymétrique* par Maximum de Vraisemblance (`BFGS`).

### Lancer l'entraînement en une commande
Placez `train.parquet` à la racine du dépôt (ou passez `--data /chemin/vers/train.parquet`) :
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r app/requirements-app.txt matplotlib

# Entraîne les 3 boosters LightGBM + bibliothèque KNN -> models/soh_hybrid/ et submissions/soh_hybrid/
python train.py

# Optionnel : relance aussi les 5 plis CV et recalibre les paramètres RUL (Student-t / Laplace)
python train.py --calibrate-rul
```
