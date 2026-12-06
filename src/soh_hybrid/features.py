"""Caractéristiques causales partagées entre l'entraînement et l'inférence."""
import numpy as np

FEATURES = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min",
    "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu",
]
I = {name: k for k, name in enumerate(FEATURES)}
USE = ["v_mean", "v_std", "i_rms", "t_mean", "t_min", "t_max", "soc_mean", "soc_std",
       "rest_fraction", "charge_Ah", "duration_hours", "max_rest_hours"]
REC = ["duration_hours", "i_rms", "v_mean", "v_std", "t_mean", "t_max", "soc_mean",
       "soc_std", "rest_fraction"]
CUM = ["high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
       "high_c_rate_hours_cumulative"]
HEAD = ["t_mean", "t_max", "i_rms", "soc_mean", "soc_std", "v_mean", "v_std",
        "duration_hours", "rest_fraction"]
NAN = float("nan")


def to_matrix(df):
    """DataFrame d'historique -> matrice float (n, 27) dans l'ordre FEATURES."""
    return np.column_stack([np.asarray(df[c], dtype=float) for c in FEATURES])


def _med(a):
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else NAN


def checkups(X):
    """CU distincts visibles dans l'historique : EFC, SoH, ligne d'apparition."""
    e, s = X[:, I["EFC_last_cu"]], X[:, I["soh_last_cu"]]
    pos = np.nonzero(np.isfinite(e) & np.isfinite(s))[0]
    if not pos.size:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=int)
    e, s = e[pos], s[pos]
    keep = np.r_[True, np.diff(e) != 0]
    return e[keep], s[keep], pos[keep]


def origin_features(X):
    """Résumé causal de l'historique X (dernière ligne = origine). Retourne (dict, ancre)."""
    n = len(X)
    efc_o = float(X[-1, I["EFC"]])
    E, S, P = checkups(X)
    K = len(E)
    if K == 0:  # aucun CU encore disponible : ancre neutre
        E, S, P = np.array([0.0]), np.array([100.0]), np.array([0])

    def slope(i, j):
        return 100.0 * (S[i] - S[j]) / max(E[j] - E[i], 1e-6)

    f = {
        "n_rows": n, "efc_o": efc_o, "age_o": float(X[-1, I["age_days"]]),
        "K": K, "S_K": S[-1], "E_K": E[-1], "gap": efc_o - E[-1],
        "S_1": S[0], "loss": S[0] - S[-1],
        "r1": slope(-2, -1) if K >= 2 else NAN,
        "r2": slope(-3, -1) if K >= 3 else NAN,
        "r4": slope(-5, -1) if K >= 5 else NAN,
        "rprev": slope(-3, -2) if K >= 3 else NAN,
        "rall": slope(0, -1) if K >= 2 else NAN,
        "sp_last": E[-1] - E[-2] if K >= 2 else NAN,
        "sp_med": float(np.median(np.diff(E))) if K >= 2 else NAN,
    }
    f["accel"] = f["r1"] - f["rprev"]
    skip = 3 if n > 8 else 0  # premières lignes perturbées par le CU initial
    body, rec, early = X[skip:], X[-24:], X[skip:35]
    for c in USE:
        f["m_" + c] = _med(body[:, I[c]])
    for c in REC:
        f["r_" + c] = _med(rec[:, I[c]])
    de = body[:, I["delta_EFC"]]
    cap = _med(np.where(de > 0.5, body[:, I["charge_Ah"]] / np.maximum(de, 1e-6), NAN))
    f["cap"] = cap
    f["crate"] = f["m_i_rms"] / cap if cap and np.isfinite(cap) else NAN
    f["t_span"] = f["m_t_max"] - f["m_t_min"]
    at = X[max(P[-1] - 12, 0):P[-1] + 13]  # fenêtre autour du dernier CU
    for c in ["duration_hours", "i_rms", "v_std"]:
        e0, a0 = _med(early[:, I[c]]), _med(at[:, I[c]])
        f["q_" + c] = f["r_" + c] / e0 if e0 else NAN       # dérive depuis le début de vie
        f["g_" + c] = f["r_" + c] / a0 if a0 else NAN       # dérive depuis le dernier CU
    f["d_v_mean"] = f["r_v_mean"] - _med(early[:, I["v_mean"]])
    for c in CUM:
        f["c_" + c[:-17]] = float(X[-1, I[c]]) / max(efc_o, 1e-6)
    f["days_per_efc"] = f["age_o"] / max(efc_o, 1e-6)
    # Caractéristiques physiques proposées par l'équipe (groupes retenus par la sélection)
    eps, s_k, e_k = 1e-5, f["S_K"], f["E_K"]
    f["delta_EFC_since_cu"] = max(0.0, efc_o - e_k)
    f["soh_degradation_rate"] = (100.0 - s_k) / (e_k + eps) if e_k > 0.1 else 0.0
    f["expected_soh_linear"] = s_k - f["soh_degradation_rate"] * f["delta_EFC_since_cu"]
    last, age = X[-1], f["age_o"]
    hot, cold = last[I["hot_hours_cumulative"]], last[I["cold_hours_cumulative"]]
    f["sei_calendar_stress"] = last[I["high_soc_hours_cumulative"]] * hot
    f["plating_risk_score"] = cold * last[I["high_c_rate_hours_cumulative"]]
    f["harsh_life_fraction"] = (hot + cold) / (age * 24.0 + eps)
    f["efc_per_day"] = efc_o / (age + eps)
    w = X[-24:]
    irms, chg = w[:, I["i_rms"]], w[:, I["charge_Ah"]]
    f["thermal_sensitivity_per_amp"] = _med(np.where(irms > 0.01, w[:, I["t_delta"]] / (irms + eps), 0.0))
    f["coulombic_efficiency_seg"] = _med(np.where(
        chg > 0.01, np.clip(w[:, I["discharge_Ah"]] / (chg + eps), 0.0, 2.0), 1.0))
    head = X[skip:200]  # signature d'usage de début de vie, comparable entre cellules
    for c in HEAD:
        f["e_" + c] = _med(head[:, I[c]])
    f["e_crate"] = f["e_i_rms"] / cap if cap and np.isfinite(cap) else NAN
    return f, (float(S[-1]), float(E[-1]))


def pair_matrix(f, names, target_efc):
    """Croise un résumé d'origine avec ses cibles -> matrice (m, len(names)+k)."""
    t = np.asarray(target_efc, dtype=float)
    h = t - f["E_K"]
    base = np.array([f[k] for k in names], dtype=float)
    out = np.empty((len(t), len(base) + len(PAIR)), dtype=np.float32)
    out[:, :len(base)] = base
    k = len(base)
    out[:, k] = h
    out[:, k + 1] = t - f["efc_o"]
    out[:, k + 2] = t
    out[:, k + 3] = f["r1"] * h / 100.0
    out[:, k + 4] = f["r2"] * h / 100.0
    out[:, k + 5] = f["rall"] * h / 100.0
    return out


PAIR = ["h", "h_o", "efc_t", "lin_r1", "lin_r2", "lin_rall"]
