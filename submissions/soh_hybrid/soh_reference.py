"""Bibliothèque de courbes de référence : cellules d'entraînement aux usages les plus proches."""
import numpy as np

DESC = ["e_t_mean", "e_t_max", "e_crate", "e_soc_mean", "e_soc_std", "e_v_mean", "e_v_std",
        "e_duration_hours", "e_rest_fraction", "cap"]
KNN = ["kd", "kt", "k1", "ks", "kabs", "kcover", "k_d1", "k_d3", "k_rmin", "k_end"]
TOP = 5


def curve(efc, soh, x):
    """SoH d'une cellule de référence à l'EFC x, prolongé linéairement après sa fin de vie."""
    y = np.interp(x, efc, soh)
    m = max(20, len(efc) // 7)
    tail = min(0.0, (soh[-1] - soh[-m]) / max(efc[-1] - efc[-m], 1e-6)) if len(efc) > m else 0.0
    return np.where(x > efc[-1], soh[-1] + tail * (x - efc[-1]), y)


class Library:
    def __init__(self, Z, efc, soh, start):
        self.Z, self.efc, self.soh, self.start = Z, efc, soh, start
        self.scale = np.nanstd(Z, axis=0) + 1e-6
        self.end = np.array([efc[start[j + 1] - 1] for j in range(len(Z))])

    @classmethod
    def build(cls, descs, curves):
        start = np.cumsum([0] + [len(e) for e, _ in curves])
        return cls(np.asarray(descs, float), np.concatenate([e for e, _ in curves]),
                   np.concatenate([s for _, s in curves]), start)

    def arrays(self):
        return dict(Z=self.Z, efc=self.efc.astype(np.float32), soh=self.soh.astype(np.float32),
                    start=self.start)

    def query(self, z, E, S, targets, allowed=None):
        """Colonnes KNN (m, len(KNN)) pour une origine : z signature, (E, S) CU connus."""
        t = np.asarray(targets, dtype=float)
        d = np.sqrt(np.nanmean(((self.Z - z) / self.scale) ** 2, axis=1))
        d[~np.isfinite(d)] = 1e3
        if allowed is not None:
            d = np.where(allowed, d, np.inf)
        order = np.argsort(d)[:TOP]
        order = order[np.isfinite(d[order])]
        out = np.full((len(t), len(KNN)), np.nan, dtype=np.float32)
        if not order.size:
            return out
        wc = 1.0 / (d[order] ** 2 + 0.05)
        wc /= wc.sum()
        deltas, levels, rms, scl, cover = [], [], [], [], []
        for j in order:
            e, s = self.efc[self.start[j]:self.start[j + 1]], self.soh[self.start[j]:self.start[j + 1]]
            ref = curve(e, s, E)
            deltas.append(ref[-1] - curve(e, s, t))
            levels.append(S[-1] - (ref[-1] - deltas[-1]))
            rms.append(float(np.sqrt(np.mean((ref - S) ** 2))))
            scl.append(float(np.clip((S[0] - S[-1] + 1.0) / (ref[0] - ref[-1] + 1.0), 0.5, 2.0)))
            cover.append(t <= e[-1])
        deltas, rms = np.array(deltas), np.array(rms)
        wt = wc * np.exp(-(rms / 2.0) ** 2) + 1e-9
        wt /= wt.sum()
        out[:, 0] = wc @ deltas
        out[:, 1] = wt @ deltas
        out[:, 2] = deltas[0]
        out[:, 3] = (wc * np.array(scl)) @ deltas
        out[:, 4] = wc @ np.array(levels)
        out[:, 5] = wc @ np.array(cover, dtype=float)
        out[:, 6] = d[order[0]]
        out[:, 7] = d[order[min(2, len(order) - 1)]]
        out[:, 8] = rms.min()
        out[:, 9] = wc @ self.end[order]
        return out
