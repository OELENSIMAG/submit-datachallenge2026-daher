"""Daher AeroHealth — Cockpit d'Aide à la Décision Maintenance & RUL Aéronautique.

Application interactive Streamlit autonome (dépôt GitHub Daher Data Challenge 2026) :
  - Modèle hybride causal LightGBM + courbes de référence (`submissions/soh_hybrid`)
  - RUL déterministe et conversion calendaire en jours restants
  - Modélisation probabiliste à double horloge (ancienneté Check-Up + horizon) et queues lourdes
  - Tunnel de confiance [5 %, 95 %], courbe de survie S(Δe), décision Go / No-Go et simulateur Check-Up

Lancement depuis la racine du dépôt :
    ./run_app.sh
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# Chemins relatifs autonomes à l'intérieur du dépôt GitHub
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SUB_DIR = REPO_ROOT / "submissions" / "soh_hybrid"
PARAMS_PATH = APP_DIR / "residual_choice_a_params.json"
FLEET_META_PATH = APP_DIR / "fleet_metadata.json"
DEMO_PARQUET_PATH = APP_DIR / "demo_cells.parquet"
FIG_DIR = APP_DIR / "figures"

if str(SUB_DIR) not in sys.path:
    sys.path.insert(0, str(SUB_DIR))

import soh_features as F  # noqa: E402
import soh_reference as R  # noqa: E402

SOH_EOL = 80.0

NAVY = "#0D2340"
BLUE = "#1B5FAA"
RED = "#C9352B"
GREEN = "#18794E"
AMBER = "#B45309"
GRAY = "#475569"

PRESET_CELLS = {
    "cell_47ec3138ea08449d": ("Cas de référence (slides) — Dégradation progressive (~782 EFC)", 258.0),
    "cell_e16f117c488ba4fc": ("Dégradation intermédiaire avec accélération (~459 EFC)", 180.0),
    "cell_cb39a47217e9a886": ("Exploitation longue durée (~889 EFC)", 340.0),
    "cell_aa082d928e6a3706": ("Vieillissement rapide / Knee-point précoce (~99 EFC)", 45.0),
    "cell_fbbc9e35cef526ff": ("Endurance élevée haute longévité (~1720 EFC)", 600.0),
}


# ---------------------------------------------------------------------------
# Chargement mis en cache
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle hybride LightGBM et de la bibliothèque de référence...")
def load_hybrid_resources():
    meta = json.loads((SUB_DIR / "meta.json").read_text(encoding="utf-8"))
    boosters = [lgb.Booster(model_file=str(p)) for p in sorted(SUB_DIR.glob("gbdt_*.txt"))]
    lib_npz = np.load(SUB_DIR / "library.npz")
    library = R.Library(
        lib_npz["Z"],
        lib_npz["efc"].astype(float),
        lib_npz["soh"].astype(float),
        lib_npz["start"],
    )
    residual_params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    fleet_meta = json.loads(FLEET_META_PATH.read_text(encoding="utf-8"))
    return {
        "names": meta["names"],
        "end_hint": meta["end_hint"],
        "boosters": boosters,
        "lib": library,
        "residual_params": residual_params,
        "all_131_cell_ids": fleet_meta["cell_ids_sorted"],
        "fleet_stress": pd.DataFrame(fleet_meta["fleet_stress"]),
    }


@st.cache_data(show_spinner="Chargement des données cellules...")
def load_cells_dataframe():
    full_pq = REPO_ROOT / "train.parquet"
    is_full_train = full_pq.exists()
    pq_to_read = full_pq if is_full_train else DEMO_PARQUET_PATH
    df = pd.read_parquet(pq_to_read).sort_values(["cell_id", "point_index"]).reset_index(drop=True)

    meta = json.loads(FLEET_META_PATH.read_text(encoding="utf-8"))
    idx_map = {cid: idx for idx, cid in enumerate(meta["cell_ids_sorted"])}

    summary_rows = []
    for cid in sorted(df["cell_id"].unique().tolist()):
        sub = df[df["cell_id"] == cid]
        efc = sub["EFC"].to_numpy(float)
        soh = sub["soh_pct"].to_numpy(float)
        below = np.flatnonzero(soh <= SOH_EOL)
        eol_efc = float(efc[below[0]]) if below.size else float("nan")
        summary_rows.append(
            {
                "lib_idx": idx_map.get(cid, -1),
                "cell_id": cid,
                "domain_id": str(sub["domain_id"].iloc[0]),
                "n_rows": len(sub),
                "max_efc": float(efc[-1]),
                "min_soh": float(soh.min()),
                "eol_efc": eol_efc,
                "max_days": float(sub["age_days"].iloc[-1]),
            }
        )
    return df, pd.DataFrame(summary_rows), is_full_train


# ---------------------------------------------------------------------------
# Prédiction SoH, cellules jumelles et RUL probabiliste
# ---------------------------------------------------------------------------
def predict_soh_and_neighbors(
    res: dict,
    history_df: pd.DataFrame,
    target_efc: np.ndarray,
    exclude_lib_idx: int | None = None,
    simulate_fresh_cu_soh: float | None = None,
):
    hist = history_df.copy()
    if simulate_fresh_cu_soh is not None:
        efc_now = float(hist["EFC"].iloc[-1])
        hist.iloc[-1, hist.columns.get_loc("has_cu")] = True
        hist.iloc[-1, hist.columns.get_loc("EFC_last_cu")] = efc_now
        hist.iloc[-1, hist.columns.get_loc("soh_last_cu")] = float(simulate_fresh_cu_soh)

    t = np.asarray(target_efc, dtype=float).reshape(-1)
    X = F.to_matrix(hist)
    f, (s_k, e_k) = F.origin_features(X)
    E, S, _ = F.checkups(X)
    if not len(E):
        E, S = np.array([e_k]), np.array([s_k])

    z = np.array([f[k] for k in R.DESC])
    lib: R.Library = res["lib"]

    knn_cols = lib.query(z, E, S, t)
    cols = [F.pair_matrix(f, res["names"], t), knn_cols]
    if res["end_hint"]:
        cols.append(np.column_stack([np.full(len(t), t.max() - f["efc_o"]), np.full(len(t), t.max())]))
    M = np.hstack(cols).astype(np.float32)
    loss = np.mean([b.predict(M, num_threads=1) for b in res["boosters"]], axis=0)
    pred = np.clip(np.where(np.isfinite(s_k - loss), s_k - loss, s_k), 0.0, 105.0)

    all_ids = res["all_131_cell_ids"]
    d = np.sqrt(np.nanmean(((lib.Z - z) / lib.scale) ** 2, axis=1))
    d[~np.isfinite(d)] = 1e3
    if exclude_lib_idx is not None and exclude_lib_idx >= 0:
        d = np.where(np.arange(len(lib.Z)) != int(exclude_lib_idx), d, np.inf)
    order = np.argsort(d)[: R.TOP]

    neighbors = []
    for j in order:
        e_ref = lib.efc[lib.start[j] : lib.start[j + 1]]
        s_ref = lib.soh[lib.start[j] : lib.start[j + 1]]
        below = np.flatnonzero(s_ref <= SOH_EOL)
        eol_ref = float(e_ref[below[0]]) if below.size else float("nan")
        neighbors.append(
            {
                "cell_id": all_ids[int(j)] if int(j) < len(all_ids) else f"ref_{j}",
                "distance": float(d[j]),
                "max_efc": float(e_ref[-1]),
                "eol_efc": eol_ref,
                "efc": e_ref,
                "soh": s_ref,
            }
        )

    return pred, f, (E, S), neighbors


def compute_rul_and_bands(
    efc_0: float,
    efc_last_cu: float,
    delta_e: np.ndarray,
    s_hat: np.ndarray,
    residual_cfg: dict,
    law_choice: str = "laplace_asymmetric",
    confidence_level: float = 0.95,
    soh_threshold: float = SOH_EOL,
):
    u_0 = max(0.0, float(efc_0) - float(efc_last_cu))
    s_mono = np.minimum.accumulate(np.asarray(s_hat, dtype=float))

    sp = residual_cfg["sigma"]
    if law_choice == "normal_naive":
        sig = 2.49 + 0.0038 * delta_e
        dist = stats.norm(loc=0.0, scale=1.0)
    else:
        sig = sp["a"] + sp["b1_cu_age"] * u_0 + sp["b2_delta_e"] * delta_e
        if law_choice == "student_t":
            lp = residual_cfg["laws"]["student_t"]
            dist = stats.t(df=lp["df"], loc=lp["loc"], scale=lp["scale"])
        else:
            lp = residual_cfg["laws"]["laplace_asymmetric"]
            dist = stats.laplace_asymmetric(kappa=lp["kappa"], loc=lp["loc"], scale=lp["scale"])

    survival = np.minimum.accumulate(dist.sf((soh_threshold - s_mono) / sig))

    def crossing_horizon(curve_vals: np.ndarray, level: float) -> tuple[float, bool]:
        if curve_vals[0] <= level:
            return 0.0, True
        if curve_vals[-1] > level:
            return float(delta_e[-1]), False
        k = int(np.flatnonzero(curve_vals <= level)[0])
        v0, v1 = curve_vals[k - 1], curve_vals[k]
        e0, e1 = delta_e[k - 1], delta_e[k]
        return float(e0 + (v0 - level) / max(v0 - v1, 1e-12) * (e1 - e0)), True

    rul_det, det_reached = crossing_horizon(s_mono, soh_threshold)
    rul_safe, safe_reached = crossing_horizon(survival, confidence_level)

    q_low = float(dist.ppf(0.05))
    q_high = float(dist.ppf(0.95))
    q_conf = float(dist.ppf(1.0 - confidence_level))

    return {
        "u_0": u_0,
        "s_mono": s_mono,
        "sigma": sig,
        "survival": survival,
        "soh_low_5": s_mono + q_low * sig,
        "soh_high_95": s_mono + q_high * sig,
        "soh_safety_curve": s_mono + q_conf * sig,
        "rul_det": rul_det,
        "det_reached": det_reached,
        "rul_safe": rul_safe,
        "safe_reached": safe_reached,
    }


# ---------------------------------------------------------------------------
# Interface Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Daher AeroHealth — Du SoH à la RUL Aéronautique",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }}
    .aero-banner {{
        background: linear-gradient(120deg, {NAVY} 0%, #163B68 100%);
        color: white;
        padding: 1.15rem 1.5rem;
        border-radius: 12px;
        border-bottom: 4px solid {RED};
        margin-bottom: 1rem;
    }}
    .aero-banner h1 {{
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: white;
    }}
    .aero-banner p {{
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
        color: #DCEAFB;
    }}
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid {BLUE};
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        height: 100%;
    }}
    .kpi-title {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {GRAY};
        font-weight: 600;
        margin-bottom: 0.2rem;
    }}
    .kpi-value {{
        font-size: 1.4rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.2;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {GRAY};
        margin-top: 0.2rem;
    }}
    .verdict-go {{
        background: #ECFDF3;
        border: 1.5px solid {GREEN};
        border-left: 7px solid {GREEN};
        border-radius: 10px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 1rem;
    }}
    .verdict-nogo {{
        background: #FDF0EF;
        border: 1.5px solid {RED};
        border-left: 7px solid {RED};
        border-radius: 10px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 1rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

res = load_hybrid_resources()
fleet_df, fleet_summary, is_full_train = load_cells_dataframe()
stress_df = res["fleet_stress"]
available_cells = fleet_summary["cell_id"].tolist()

# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Paramètres d'Inspection")

    source_label = (
        "Flotte complète (`train.parquet` — 131 cellules)"
        if is_full_train
        else "Flotte démo intégrée (18 cellules)"
    )
    source_mode = st.radio(
        "Source de données batterie",
        [source_label, "Importer un fichier (.parquet / .csv)"],
        index=0,
    )

    selected_lib_idx = None
    if not source_mode.startswith("Importer"):
        preset_labels = [
            f"⭐ {cid} — {desc}" for cid, (desc, _) in PRESET_CELLS.items() if cid in available_cells
        ] + [f"🔎 Choisir parmi les {len(available_cells)} cellules disponibles..."]
        preset_pick = st.selectbox("Sélection rapide (cas types)", preset_labels, index=0)

        if preset_pick.startswith("⭐"):
            selected_cell_id = preset_pick.split(" ")[1]
            default_efc_0 = PRESET_CELLS[selected_cell_id][1]
        else:
            default_idx = available_cells.index("cell_47ec3138ea08449d") if "cell_47ec3138ea08449d" in available_cells else 0
            selected_cell_id = st.selectbox("Identifiant cellule (`cell_id`)", available_cells, index=default_idx)
            default_efc_0 = None

        cell_df = fleet_df[fleet_df["cell_id"] == selected_cell_id].reset_index(drop=True)
        selected_lib_idx = int(
            fleet_summary.loc[fleet_summary["cell_id"] == selected_cell_id, "lib_idx"].iloc[0]
        )
    else:
        up = st.file_uploader("Historique capteur batterie", type=["parquet", "csv"])
        if up is not None:
            uploaded_df = pd.read_parquet(up) if up.name.endswith(".parquet") else pd.read_csv(up)
            if "cell_id" in uploaded_df.columns and uploaded_df["cell_id"].nunique() > 1:
                chosen_up = st.selectbox("Cellule du fichier", sorted(uploaded_df["cell_id"].unique()))
                cell_df = uploaded_df[uploaded_df["cell_id"] == chosen_up].sort_values("EFC").reset_index(drop=True)
                selected_cell_id = str(chosen_up)
            else:
                cell_df = uploaded_df.sort_values("EFC").reset_index(drop=True)
                selected_cell_id = up.name
            default_efc_0 = None
        else:
            st.info("Glissez un fichier ou explorez la cellule de démonstration chargée par défaut.")
            selected_cell_id = "cell_47ec3138ea08449d"
            cell_df = fleet_df[fleet_df["cell_id"] == selected_cell_id].reset_index(drop=True)
            selected_lib_idx = int(
                fleet_summary.loc[fleet_summary["cell_id"] == selected_cell_id, "lib_idx"].iloc[0]
            )
            default_efc_0 = 258.0

    efc_all = cell_df["EFC"].to_numpy(float)
    min_efc = float(max(efc_all[min(5, len(efc_all) - 1)], 5.0))
    soh_valid = cell_df["soh_pct"].to_numpy(float) if "soh_pct" in cell_df.columns else np.full(len(cell_df), 90.0)
    above_82 = np.flatnonzero(soh_valid > 81.5)
    max_inspect_efc = float(efc_all[above_82[-1]]) if above_82.size > 5 else float(efc_all[-2])
    max_inspect_efc = max(max_inspect_efc, min_efc + 5.0)

    init_val = (
        float(np.clip(default_efc_0, min_efc, max_inspect_efc))
        if default_efc_0 is not None
        else float(np.clip(0.35 * max_inspect_efc, min_efc, max_inspect_efc))
    )

    efc_0_target = st.slider(
        "Instant actuel d'inspection EFC₀",
        min_value=round(min_efc, 1),
        max_value=round(max_inspect_efc, 1),
        value=round(init_val, 1),
        step=2.0,
    )

    st.markdown("---")
    st.markdown("### 🛫 Mission & Sécurité")
    mission_cycles = st.slider("Horizon de la mission prévue Δe_vol (cycles EFC)", 20, 600, 350, 10)
    conf_pct = st.select_slider("Niveau de fiabilité exigé (1 − α)", options=[85, 90, 95, 98, 99], value=95)
    confidence_level = conf_pct / 100.0

    law_label_map = {
        "Laplace Asymétrique + Horloge Check-Up (Calibré 95 %)": "laplace_asymmetric",
        "Student-t + Horloge Check-Up (Queues extrêmes ν=1.8)": "student_t",
        "1re hypothèse naïve : Normale N(0, (a+bΔe)²)": "normal_naive",
    }
    law_choice_label = st.selectbox("Modélisation de l'incertitude", list(law_label_map.keys()), index=0)
    law_choice = law_label_map[law_choice_label]

    st.markdown("---")
    st.markdown("### 🔧 Maintenance Frugale")
    simulate_cu_now = st.toggle(
        "Simuler un Check-Up effectué aujourd'hui (u₀ → 0)",
        value=False,
    )
    show_true_future = st.checkbox("Afficher le futur réel (mode validation jury)", value=True)
    show_neighbors = st.checkbox("Superposer les 5 cellules historiques jumelles", value=False)

# ---------------------------------------------------------------------------
# Calculs causaux temps réel
# ---------------------------------------------------------------------------
origin_idx = int(np.clip(np.searchsorted(efc_all, efc_0_target), 1, len(cell_df) - 1))
history_df = cell_df.iloc[: origin_idx + 1].copy()
future_df = cell_df.iloc[origin_idx:].copy()

efc_0 = float(history_df["EFC"].iloc[-1])
age_day_0 = float(history_df["age_days"].iloc[-1])
days_per_efc = age_day_0 / max(efc_0, 1e-6)

has_cu_0 = bool(history_df["has_cu"].iloc[-1])
efc_last_cu_raw = (
    float(history_df["EFC_last_cu"].iloc[-1])
    if (has_cu_0 and np.isfinite(history_df["EFC_last_cu"].iloc[-1]))
    else 0.0
)

max_grid_h = max(850.0, float(efc_all[-1] - efc_0) + 180.0, float(mission_cycles) + 150.0)
delta_e_grid = np.arange(2.0, max_grid_h + 2.0, 2.0)
target_efc_grid = efc_0 + delta_e_grid
residual_cfg = res["residual_params"]["unfiltered_all_pairs"]

s_hat_base, feat_0, (cu_efcs, cu_sohs), neighbors = predict_soh_and_neighbors(
    res, history_df, target_efc_grid, exclude_lib_idx=selected_lib_idx
)
out_base = compute_rul_and_bands(
    efc_0=efc_0,
    efc_last_cu=efc_last_cu_raw,
    delta_e=delta_e_grid,
    s_hat=s_hat_base,
    residual_cfg=residual_cfg,
    law_choice=law_choice,
    confidence_level=confidence_level,
)

current_soh_est = float(
    predict_soh_and_neighbors(res, history_df, np.array([efc_0 + 0.1]), exclude_lib_idx=selected_lib_idx)[0][0]
)
true_soh_now = float(history_df["soh_pct"].iloc[-1]) if "soh_pct" in history_df.columns else current_soh_est

anchor_cu_soh = true_soh_now if show_true_future else current_soh_est
s_hat_fresh_cu, _, _, _ = predict_soh_and_neighbors(
    res, history_df, target_efc_grid, exclude_lib_idx=selected_lib_idx, simulate_fresh_cu_soh=anchor_cu_soh
)
out_fresh_cu = compute_rul_and_bands(
    efc_0=efc_0,
    efc_last_cu=efc_0,
    delta_e=delta_e_grid,
    s_hat=s_hat_fresh_cu,
    residual_cfg=residual_cfg,
    law_choice=law_choice,
    confidence_level=confidence_level,
)

active_out = out_fresh_cu if simulate_cu_now else out_base

true_rul = float("nan")
if "soh_pct" in cell_df.columns:
    soh_full = cell_df["soh_pct"].to_numpy(float)
    below_eol = np.flatnonzero(soh_full <= SOH_EOL)
    if below_eol.size:
        k_eol = int(below_eol[0])
        if k_eol == 0:
            efc_eol_true = float(efc_all[0])
        else:
            s0, s1 = soh_full[k_eol - 1], soh_full[k_eol]
            e0, e1 = efc_all[k_eol - 1], efc_all[k_eol]
            efc_eol_true = float(e0 + (s0 - SOH_EOL) / max(s0 - s1, 1e-9) * (e1 - e0))
        true_rul = max(0.0, efc_eol_true - efc_0)

mission_surv = float(np.interp(mission_cycles, delta_e_grid, active_out["survival"]))
mission_soh_pred = float(np.interp(mission_cycles, delta_e_grid, active_out["s_mono"]))
mission_soh_low = float(np.interp(mission_cycles, delta_e_grid, active_out["soh_safety_curve"]))
is_go = mission_surv >= confidence_level

rul_det_days = active_out["rul_det"] * days_per_efc
rul_safe_days = active_out["rul_safe"] * days_per_efc
mission_days = mission_cycles * days_per_efc
gain_cu_cycles = out_fresh_cu["rul_safe"] - out_base["rul_safe"]

# ---------------------------------------------------------------------------
# Bandeau supérieur + KPIs
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="aero-banner">
        <h1>✈️ Daher AeroHealth — Du SoH à la RUL Aéronautique Certifiée</h1>
        <p>Cockpit d'inspection batterie, quantification d'incertitude à queues lourdes & décision opérationnelle <b>Go / No-Go</b> &nbsp;|&nbsp; <i>Équipe Ensimag 3A × Master IA & MSIAM</i></p>
    </div>
    """,
    unsafe_allow_html=True,
)

if is_go:
    st.markdown(
        f"""
        <div class="verdict-go">
            <span style="font-size:1.18rem; font-weight:800; color:{GREEN};">
                ✅ GO — VOL AUTORISÉ POUR LA MISSION DE {mission_cycles} CYCLES (~{mission_days:.0f} JOURS)
            </span><br>
            <span style="font-size:0.9rem; color:{NAVY};">
                Probabilité de survie au-dessus de 80 % : <b>{mission_surv*100:.1f} %</b> (exigence fixée : <b>{conf_pct} %</b>) &nbsp;•&nbsp;
                SoH prédit en fin de mission : <b>{mission_soh_pred:.1f} %</b> (plancher garanti à {conf_pct} % : <b>{mission_soh_low:.1f} %</b>).
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    cu_rescue_surv = float(np.interp(mission_cycles, delta_e_grid, out_fresh_cu["survival"]))
    rescue_hint = (
        f"💡 <b>Recommandation frugale :</b> un simple <b>Check-Up maintenant</b> remonterait la survie à <b>{cu_rescue_surv*100:.1f} %</b> et autoriserait le vol sans remplacer la batterie !"
        if (not simulate_cu_now and cu_rescue_surv >= confidence_level)
        else "🔧 <b>Action requise :</b> planifier un remplacement ou réduire l'horizon de mission avant la prochaine révision."
    )
    st.markdown(
        f"""
        <div class="verdict-nogo">
            <span style="font-size:1.18rem; font-weight:800; color:{RED};">
                🛑 NO-GO — RISQUE TROP ÉLEVÉ SUR {mission_cycles} CYCLES (~{mission_days:.0f} JOURS)
            </span><br>
            <span style="font-size:0.9rem; color:{NAVY};">
                Probabilité de survie : <b>{mission_surv*100:.1f} % &lt; {conf_pct} %</b> (risque de passer sous 80 % = <b>{(1-mission_surv)*100:.1f} %</b>).<br>
                {rescue_hint}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">État Actuel (EFC₀)</div>
            <div class="kpi-value">{current_soh_est:.1f} %</div>
            <div class="kpi-sub">Cycle <b>{efc_0:.0f} EFC</b> • Âge {age_day_0:.0f} j</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    cu_color = GREEN if active_out["u_0"] < 15 else (AMBER if active_out["u_0"] < 80 else RED)
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{cu_color};">
            <div class="kpi-title">Ancienneté Check-Up (u₀)</div>
            <div class="kpi-value">{active_out['u_0']:.0f} cyc</div>
            <div class="kpi-sub">σ initial = <b>{active_out['sigma'][0]:.2f} pts</b> ({len(cu_efcs)} CU connus)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    det_prefix = ">" if not active_out["det_reached"] else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{BLUE};">
            <div class="kpi-title">RUL Déterministe</div>
            <div class="kpi-value">{det_prefix}{active_out['rul_det']:.0f} cyc</div>
            <div class="kpi-sub">Soit ≈ <b>{det_prefix}{rul_det_days:.0f} jours</b> d'usage</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    safe_prefix = ">" if not active_out["safe_reached"] else ""
    true_txt = (
        f"Vraie RUL : {true_rul:.0f} cyc"
        if (show_true_future and np.isfinite(true_rul))
        else f"Marge : −{max(0.0, active_out['rul_det']-active_out['rul_safe']):.0f} cyc"
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{GREEN};">
            <div class="kpi-title">RUL Garantie à {conf_pct} %</div>
            <div class="kpi-value" style="color:{GREEN};">{safe_prefix}{active_out['rul_safe']:.0f} cyc</div>
            <div class="kpi-sub">≈ <b>{safe_prefix}{rul_safe_days:.0f} jours</b> ({true_txt})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c5:
    surv_color = GREEN if is_go else RED
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{surv_color};">
            <div class="kpi-title">Survie Mission ({mission_cycles} cyc)</div>
            <div class="kpi-value" style="color:{surv_color};">{mission_surv*100:.1f} %</div>
            <div class="kpi-sub">Risque sous 80 % : <b>{(1-mission_surv)*100:.1f} %</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 1. Trajectoire SoH, Bandes & Décision Go / No-Go",
        "🔬 2. Diagnostic Physique & Cellules Jumelles",
        "📐 3. Du Modèle Gaussien Naïf aux Queues Lourdes",
        "🛩️ 4. Vue Flotte Maintenance",
    ]
)

# ===========================================================================
# ONGLET 1 : TRAJECTOIRE + SURVIE + SIMULATEUR CHECK-UP
# ===========================================================================
with tab1:
    col_left, col_right = st.columns([1.08, 1.0])

    with col_left:
        fig_traj = go.Figure()
        if show_neighbors:
            for k_n, nb in enumerate(neighbors):
                fig_traj.add_trace(
                    go.Scatter(
                        x=nb["efc"],
                        y=nb["soh"],
                        mode="lines",
                        line=dict(color="rgba(148, 163, 184, 0.40)", width=1.3),
                        name="5 cellules jumelles (réf.)" if k_n == 0 else nb["cell_id"],
                        showlegend=(k_n == 0),
                    )
                )

        fig_traj.add_trace(
            go.Scatter(
                x=target_efc_grid,
                y=active_out["soh_high_95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_traj.add_trace(
            go.Scatter(
                x=target_efc_grid,
                y=active_out["soh_low_5"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(27, 95, 170, 0.16)",
                name="Tunnel de confiance [5 % – 95 %]",
            )
        )

        if "soh_pct" in history_df.columns:
            fig_traj.add_trace(
                go.Scatter(
                    x=history_df["EFC"],
                    y=history_df["soh_pct"],
                    mode="lines",
                    line=dict(color=NAVY, width=2.8),
                    name="Passé connu",
                )
            )

        if show_true_future and "soh_pct" in future_df.columns and len(future_df) > 1:
            fig_traj.add_trace(
                go.Scatter(
                    x=future_df["EFC"],
                    y=future_df["soh_pct"],
                    mode="lines",
                    line=dict(color="#111827", width=2.2, dash="dot"),
                    name="Futur réel (caché au modèle)",
                )
            )

        fig_traj.add_trace(
            go.Scatter(
                x=target_efc_grid,
                y=active_out["s_mono"],
                mode="lines",
                line=dict(color=BLUE, width=2.8),
                name="Prévision LightGBM ŝ(Δe)",
            )
        )

        fig_traj.add_trace(
            go.Scatter(
                x=target_efc_grid,
                y=active_out["soh_safety_curve"],
                mode="lines",
                line=dict(color=RED, width=2.2, dash="dash"),
                name=f"Borne basse sécurité {conf_pct} %",
            )
        )

        if len(cu_efcs):
            cu_e_plot = np.append(cu_efcs, efc_0) if simulate_cu_now else cu_efcs
            cu_s_plot = np.append(cu_sohs, anchor_cu_soh) if simulate_cu_now else cu_sohs
            fig_traj.add_trace(
                go.Scatter(
                    x=cu_e_plot,
                    y=cu_s_plot,
                    mode="markers",
                    marker=dict(color=RED, size=9, line=dict(color="white", width=1.5)),
                    name="Check-Ups mesurés",
                )
            )

        fig_traj.add_hline(
            y=SOH_EOL,
            line_color=RED,
            line_width=1.6,
            annotation_text="Seuil fin de vie aéronautique (80 %)",
            annotation_position="bottom left",
            annotation_font_color=RED,
        )
        fig_traj.add_vline(
            x=efc_0,
            line_color=GRAY,
            line_dash="dash",
            line_width=1.5,
            annotation_text=f"Aujourd'hui ({efc_0:.0f} EFC)",
            annotation_position="top left",
        )
        fig_traj.add_vline(
            x=efc_0 + mission_cycles,
            line_color=GREEN if is_go else RED,
            line_dash="dot",
            line_width=1.8,
            annotation_text=f"Fin mission (+{mission_cycles} cyc)",
            annotation_position="top right",
        )

        fig_traj.update_layout(
            title=f"1. Trajectoire SoH & Tunnel de Confiance ({selected_cell_id})",
            xaxis_title="Cycles complets équivalents (EFC)",
            yaxis_title="État de santé — SoH (%)",
            yaxis=dict(range=[max(70.0, min(74.0, float(active_out["soh_low_5"].min()) - 1.0)), 102.0]),
            template="plotly_white",
            height=455,
            margin=dict(l=45, r=20, t=50, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0, font=dict(size=11)),
        )
        st.plotly_chart(fig_traj, width="stretch")

    with col_right:
        fig_surv = go.Figure()
        fig_surv.add_trace(
            go.Scatter(
                x=delta_e_grid,
                y=active_out["survival"] * 100.0,
                mode="lines",
                line=dict(color=BLUE, width=3.0),
                name="Courbe de survie S(Δe) = P(SoH > 80 %)",
            )
        )

        if not simulate_cu_now and out_base["u_0"] > 15.0:
            fig_surv.add_trace(
                go.Scatter(
                    x=delta_e_grid,
                    y=out_fresh_cu["survival"] * 100.0,
                    mode="lines",
                    line=dict(color=GREEN, width=1.9, dash="dashdot"),
                    name="Survie potentielle après Check-Up immédiat",
                )
            )

        fig_surv.add_trace(
            go.Scatter(
                x=[mission_cycles],
                y=[mission_surv * 100.0],
                mode="markers+text",
                marker=dict(color=GREEN if is_go else RED, size=14, line=dict(color="white", width=2)),
                text=[f"{'GO' if is_go else 'NO-GO'} ({mission_surv*100:.1f} %)"],
                textposition="top right",
                name=f"Mission {mission_cycles} cyc",
            )
        )

        fig_surv.add_hline(
            y=conf_pct,
            line_color=RED,
            line_dash="dash",
            line_width=1.6,
            annotation_text=f"Fiabilité exigée ({conf_pct} %)",
            annotation_position="bottom left",
            annotation_font_color=RED,
        )

        if active_out["safe_reached"]:
            fig_surv.add_vline(
                x=active_out["rul_safe"],
                line_color=RED,
                line_width=2.0,
                annotation_text=f"RUL {conf_pct}% = {active_out['rul_safe']:.0f} cyc",
                annotation_position="top left",
                annotation_font_color=RED,
            )
        if active_out["det_reached"]:
            fig_surv.add_vline(
                x=active_out["rul_det"],
                line_color=BLUE,
                line_dash="dashdot",
                line_width=1.6,
                annotation_text=f"RUL dét. = {active_out['rul_det']:.0f} cyc",
                annotation_position="bottom right",
                annotation_font_color=BLUE,
            )
        if show_true_future and np.isfinite(true_rul):
            fig_surv.add_vline(
                x=true_rul,
                line_color="#111827",
                line_width=2.2,
                annotation_text=f"Vraie RUL = {true_rul:.0f} cyc",
                annotation_position="top right",
            )

        xmax_surv = max(
            mission_cycles * 1.25,
            active_out["rul_det"] * 1.22 if active_out["det_reached"] else 500.0,
            (true_rul * 1.2 if np.isfinite(true_rul) else 300.0),
        )
        fig_surv.update_layout(
            title=f"2. Courbe de Survie S(Δe) & Décision Go / No-Go à {conf_pct} %",
            xaxis_title="Horizon futur Δe à partir d'aujourd'hui (cycles EFC)",
            yaxis_title="Probabilité de survie S(Δe) (%)",
            xaxis=dict(range=[0.0, min(float(delta_e_grid[-1]), xmax_surv)]),
            yaxis=dict(range=[0.0, 103.0]),
            template="plotly_white",
            height=455,
            margin=dict(l=45, r=20, t=50, b=45),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="left", x=0, font=dict(size=11)),
        )
        st.plotly_chart(fig_surv, width="stretch")

    st.markdown("#### 🔧 Aide à la planification des Check-Ups (Frugalité des essais)")
    b1_col, b2_col, b3_col = st.columns(3)
    b1_col.metric(
        "Sans nouveau Check-Up",
        f"{out_base['rul_safe']:.0f} cycles garantis",
        f"u₀ = {out_base['u_0']:.0f} cycles sans contrôle (σ₀ = {out_base['sigma'][0]:.2f} pts)",
        delta_color="off",
    )
    b2_col.metric(
        "Après un Check-Up aujourd'hui (u₀ = 0)",
        f"{out_fresh_cu['rul_safe']:.0f} cycles garantis",
        f"{gain_cu_cycles:+.0f} cycles certifiés (~{gain_cu_cycles*days_per_efc:+.0f} jours)",
    )
    b3_col.info(
        "**Pourquoi ce gain ?** Dans $\\sigma(o,\\Delta e) = a + b_1(\\text{EFC}_0 - \\text{EFC}_{\\text{last\\_cu}}) + b_2\\Delta e$, "
        "le poids d'oubli $b_1$ est **3,4× plus fort** par cycle que $b_2$. Faire un contrôle ponctuel efface l'incertitude accumulée."
    )

# ===========================================================================
# ONGLET 2 : INTERPRETABILITE PHYSIQUE & CELLULES JUMELLES
# ===========================================================================
with tab2:
    p_left, p_right = st.columns([1.0, 1.15])

    with p_left:
        st.markdown("#### 🌡️ Profil de stress physique vécu en vol (centiles flotte)")
        cur_metrics = {
            "Exposition Chaleur (SEI)": float(feat_0.get("c_hot", 0.0)),
            "Exposition Froid (Plating)": float(feat_0.get("c_cold", 0.0)),
            "Maintien Haut SoC": float(feat_0.get("c_high_soc", 0.0)),
            "Fort C-rate (Puissance)": float(feat_0.get("c_high_c_rate", 0.0)),
            "Stress Calendaire SEI": float(feat_0.get("sei_calendar_stress", 0.0)),
            "Vitesse de perte SoH": float(feat_0.get("soh_degradation_rate", 0.0)),
        }
        ref_cols = [
            "hot_per_efc",
            "cold_per_efc",
            "high_soc_per_efc",
            "high_crate_per_efc",
            "sei_stress",
            "deg_rate",
        ]
        percentiles = []
        for val, col_name in zip(cur_metrics.values(), ref_cols):
            arr = stress_df[col_name].to_numpy(float)
            arr = arr[np.isfinite(arr)]
            pct = float(np.mean(arr <= val) * 100.0) if arr.size else 50.0
            percentiles.append(pct)

        categories = list(cur_metrics.keys())
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=percentiles + [percentiles[0]],
                theta=categories + [categories[0]],
                fill="toself",
                fillcolor="rgba(201, 53, 43, 0.20)",
                line=dict(color=RED, width=2.4),
                name=selected_cell_id,
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[50] * (len(categories) + 1),
                theta=categories + [categories[0]],
                line=dict(color=GRAY, dash="dot", width=1.5),
                name="Médiane flotte (50 %)",
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], ticksuffix=" %")),
            template="plotly_white",
            height=390,
            margin=dict(l=45, r=45, t=30, b=30),
            legend=dict(orientation="h", y=-0.12),
        )
        st.plotly_chart(fig_radar, width="stretch")

        st.caption(
            f"**Indicateurs physiques extraits à EFC₀ = {efc_0:.0f}** : Température récente médiane = "
            f"**{feat_0.get('r_t_mean', float('nan')):.1f} °C** • Courant RMS récent = "
            f"**{feat_0.get('r_i_rms', float('nan')):.2f} A** • Cadence = **{1.0/max(days_per_efc, 1e-4):.2f} EFC/jour**."
        )

    with p_right:
        st.markdown("#### 🧬 Les 5 cellules historiques jumelles utilisées par `soh_hybrid`")
        st.write(
            "Le modèle ancre sa prévision sur les **5 batteries d'entraînement au profil d'usage début-de-vie le plus proche** "
            "(température, C-rate, profondeur de décharge, repos), garantissant une interprétabilité directe pour l'expert batterie :"
        )

        fig_nb = go.Figure()
        for nb in neighbors:
            fig_nb.add_trace(
                go.Scatter(
                    x=nb["efc"],
                    y=nb["soh"],
                    mode="lines",
                    line=dict(width=1.8),
                    name=f"{nb['cell_id'][:13]}… (d={nb['distance']:.2f})",
                )
            )
        if "soh_pct" in history_df.columns:
            fig_nb.add_trace(
                go.Scatter(
                    x=history_df["EFC"],
                    y=history_df["soh_pct"],
                    mode="lines",
                    line=dict(color=NAVY, width=3.4),
                    name=f"Cellule inspectée (jusqu'à {efc_0:.0f} EFC)",
                )
            )
        fig_nb.add_hline(y=SOH_EOL, line_color=RED, line_dash="dash")
        fig_nb.update_layout(
            xaxis_title="Cycles (EFC)",
            yaxis_title="SoH (%)",
            template="plotly_white",
            height=290,
            margin=dict(l=40, r=20, t=15, b=35),
        )
        st.plotly_chart(fig_nb, width="stretch")

        nb_table = pd.DataFrame(
            [
                {
                    "Cellule de référence": nb["cell_id"],
                    "Distance d'usage": round(nb["distance"], 3),
                    "Fin de vie observée (80 %)": f"{nb['eol_efc']:.0f} EFC" if np.isfinite(nb["eol_efc"]) else "> fin d'essai",
                    "EFC max testé": f"{nb['max_efc']:.0f} EFC",
                }
                for nb in neighbors
            ]
        )
        st.dataframe(nb_table, width="stretch", hide_index=True)

# ===========================================================================
# ONGLET 3 : DU MODELE GAUSSIEN NAIF AUX QUEUES LOURDES
# ===========================================================================
with tab3:
    st.markdown("#### 📐 Démarche mathématique : pourquoi remplacer l'hypothèse Normale ?")
    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("**1. Première hypothèse testée : $\\varepsilon \\sim \\mathcal{N}(0, (a + b\\Delta e)^2)$ — Ne fitte pas !**")
        norm_img = FIG_DIR / "normal-assumption.png"
        if norm_img.exists():
            st.image(str(norm_img), width="stretch")
        st.error(
            "Le résidu réduit $z = \\varepsilon / \\sigma(\\Delta e)$ présente un sommet très pointu et **1,28 % d'erreurs au-delà de ±4σ** "
            "(contre **0,006 %** pour une loi Normale), à cause des chutes soudaines de capacité (*knee-points*)."
        )

    with m_col2:
        st.markdown("**2. Nouvelles hypothèses : Double horloge Check-Up + Loi à queues lourdes**")
        new_img = FIG_DIR / "nouvel-histogramme-residu.png"
        if new_img.exists():
            st.image(str(new_img), width="stretch")
        st.success(
            "Avec $\\sigma(o,\\Delta e) = 0{,}68 + 0{,}0109\\,(\\text{EFC}_0 - \\text{EFC}_{\\text{last\\_cu}}) + 0{,}0032\\,\\Delta e$ "
            "et une loi de **Student-$t$ ($\\nu=1{,}80$)** / **Laplace Asymétrique** ajustée par MLE, le pic et les ailes lourdes sont capturés."
        )

    st.markdown("#### 📊 Benchmark hors-échantillon (Validation croisée 5 plis — 378 prédictions RUL sur 126 cellules)")
    bench_df = pd.DataFrame(
        [
            {"Méthode": "Processus de Wiener (script initial)", "Erreur médiane (EFC)": 194, "Erreur relative médiane": "70 %", "Couverture réelle Borne 95 %": "9 % (sous-estime 47× le bruit)"},
            {"Méthode": "Wiener avec dérive Bayésienne par cellule", "Erreur médiane (EFC)": 151, "Erreur relative médiane": "63 %", "Couverture réelle Borne 95 %": "84 % (pessimiste)"},
            {"Méthode": "LightGBM soh_hybrid + Double horloge + Student-t / Laplace", "Erreur médiane (EFC)": 43, "Erreur relative médiane": "15 %", "Couverture réelle Borne 95 %": "94,3 % (calibré)"},
        ]
    )
    st.dataframe(bench_df, width="stretch", hide_index=True)

# ===========================================================================
# ONGLET 4 : VUE FLOTTE MAINTENANCE AERONAUTIQUE
# ===========================================================================
with tab4:
    st.markdown("#### 🛩️ Supervision Flotte Batteries — Priorisation des Check-Ups et Remplacements")
    st.write(
        f"Évaluation instantanée d'une flotte d'avions pour une mission cible de **{mission_cycles} cycles** "
        f"avec exigence de sécurité **{conf_pct} %** (inspectée à 42 % de l'historique de chaque cellule) :"
    )

    @st.cache_data(show_spinner="Calcul du statut Go / No-Go sur la flotte...")
    def compute_fleet_snapshot(mission_c: int, conf_lvl: float, law_key: str):
        sample_cells = fleet_summary[fleet_summary["min_soh"] < 82.0].head(18)
        rows_out = []
        grid_f = np.arange(2.0, 900.0, 6.0)
        for row in sample_cells.itertuples():
            sub = fleet_df[fleet_df["cell_id"] == row.cell_id].reset_index(drop=True)
            o_idx = max(5, int(len(sub) * 0.42))
            h_df = sub.iloc[: o_idx + 1]
            e0 = float(h_df["EFC"].iloc[-1])
            d0 = float(h_df["age_days"].iloc[-1])
            has_c = bool(h_df["has_cu"].iloc[-1])
            elcu = float(h_df["EFC_last_cu"].iloc[-1]) if (has_c and np.isfinite(h_df["EFC_last_cu"].iloc[-1])) else 0.0

            sh, _, _, _ = predict_soh_and_neighbors(res, h_df, e0 + grid_f, exclude_lib_idx=int(row.lib_idx))
            r_b = compute_rul_and_bands(e0, elcu, grid_f, sh, residual_cfg, law_key, conf_lvl)
            surv_m = float(np.interp(mission_c, grid_f, r_b["survival"]))

            cur_est = float(sh[0])
            sh_cu, _, _, _ = predict_soh_and_neighbors(
                res, h_df, e0 + grid_f, exclude_lib_idx=int(row.lib_idx), simulate_fresh_cu_soh=cur_est
            )
            r_cu = compute_rul_and_bands(e0, e0, grid_f, sh_cu, residual_cfg, law_key, conf_lvl)
            surv_cu = float(np.interp(mission_c, grid_f, r_cu["survival"]))

            if surv_m >= conf_lvl:
                status = "🟢 GO — Vol autorisé"
                priority = 3
            elif surv_cu >= conf_lvl:
                status = "🟠 NO-GO → Check-Up suffit"
                priority = 2
            else:
                status = "🔴 NO-GO → Remplacement"
                priority = 1

            rows_out.append(
                {
                    "_prio": priority,
                    "Cellule": row.cell_id,
                    "Domaine": row.domain_id,
                    "EFC actuel": round(e0, 0),
                    "Sans Check-Up (u₀)": f"{r_b['u_0']:.0f} cyc",
                    "SoH estimé": f"{cur_est:.1f} %",
                    f"Survie ({mission_c} cyc)": f"{surv_m*100:.1f} %",
                    f"RUL {int(conf_lvl*100)}%": f"{r_b['rul_safe']:.0f} cyc",
                    "Jours garantis": f"{r_b['rul_safe'] * (d0 / max(e0, 1.0)):.0f} j",
                    "Gain si Check-Up": f"+{max(0.0, r_cu['rul_safe'] - r_b['rul_safe']):.0f} cyc",
                    "Décision Opérationnelle": status,
                }
            )
        return pd.DataFrame(rows_out).sort_values("_prio").drop(columns=["_prio"])

    fleet_snap_df = compute_fleet_snapshot(mission_cycles, confidence_level, law_choice)
    st.dataframe(fleet_snap_df, width="stretch", hide_index=True)
