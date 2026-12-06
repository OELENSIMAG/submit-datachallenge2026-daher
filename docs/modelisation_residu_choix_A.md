# Nouvelle Modélisation des Résidus RUL : Ancienneté du Check-Up + Lois Leptokurtiques (Choix A)

Ce document décrit l'audit critique de l'hypothèse gaussienne initiale sur les erreurs du modèle `lightgbm-soh-hybrid`, les nouvelles hypothèses physiques et statistiques mises en place dans [`src/rul/residual_choice_a.py`](../src/rul/residual_choice_a.py), le détail complet des calculs mathématiques et les applications concrètes (**RUL de sécurité 95 %** et décision **Go / No-Go** avant un vol).

---

## 1. Diagnostic de l'hypothèse initiale ($\varepsilon \sim \mathcal{N}(0, (a + b\,\Delta e)^2)$)

L'analyse de l'histogramme en échelle logarithmique sur les erreurs hors-échantillon (validation croisée à 5 plis, `2 131 430` paires) a mis en évidence **trois défauts** de la formulation initiale :

1. **Biais de troncature du filtre sur le futur (`soh_target > 80 %`)** :
   Filtrer sur le vrai SoH futur (`783 719` paires gardées) supprime les erreurs négatives près du seuil `80 %` et élimine les cellules à dégradation rapide aux grands horizons, ce qui donnait une pente négative non physique ($\sigma = 2{,}47 - 0{,}00046\,\Delta e$) et une forte asymétrie artificielle (`skew = +5,5`).
2. **Oubli de l'ancienneté du dernier Check-Up (`EFC_o - EFC_last_cu`)** :
   L'incertitude ne démarre pas à l'origine de prévision $\text{EFC}_o$, mais au dernier essai de capacité réel $\text{EFC}_{\text{last\_cu}}$. Mélanger des origines proches et éloignées du dernier Check-Up gonflait artificiellement l'ordonnée à l'origine ($a \approx 2{,}5 \text{ à } 4{,}1\text{ pts}$).
3. **Non-gaussianité des résidus réduits (pic pointu + queues lourdes)** :
   En échelle logarithmique, la densité empirique présente un sommet aigu en `0` et des ailes décroissant quasi linéairement (`1,85 %` au-delà de `±4`, contre `0,006 %` pour $\mathcal{N}(0, 1)$), caractéristiques des changements de régime brusques (*knee-points*).

---

## 2. Nouvelles hypothèses et équations d'ajustement

À tout instant d'origine $o$ (d'ancienneté Check-Up $u_o = \max(0,\; \text{EFC}_o - \text{EFC}_{\text{last\_cu}})$) et pour tout horizon futur $\Delta e = \text{target\_efc} - \text{EFC}_o > 0$ :

$$\text{SoH}_{\text{vrai}}(o + \Delta e) = \hat{s}(o, \Delta e) + \sigma(o, \Delta e)\cdot Z$$

### 2.1 Échelle d'incertitude causale à deux horloges
$$\sigma(o, \Delta e) = a + b_1\,(\text{EFC}_o - \text{EFC}_{\text{last\_cu}}) + b_2\,\Delta e \qquad (a > 0,\; b_1 \ge 0,\; b_2 \ge 0)$$

Ajustée par moindres carrés relatifs non-négatifs (`NNLS`) sur un pavage 2D $(u_o, \Delta e)$ pondéré de manière égale entre les cellules présentes dans chaque pavé :

| Jeu d'erreurs CV utilisé | Paires | $a$ (pt) | $b_1$ (pt / EFC sans CU) | $b_2$ (pt / EFC futur) |
|---|---|---|---|---|
| **Filtre causal d'origine (`soh_last_cu > 80 %`)** | `1 699 402` | `0,62` | `0,0085` | `0,0033` |
| **Sans aucun filtre (`100 %` des paires CV)** | `2 131 430` | `0,68` | `0,0109` | `0,0032` |

> **Enseignement métier majeur (frugalité des essais)** : $b_1$ est environ **3 fois plus élevé** que $b_2$ par cycle. Rester `100` cycles sans Check-Up dégrade davantage la certitude (`+0,85` à `+1,09` pt) que de prédire `250` cycles plus loin. Un Check-Up ponctuel remet immédiatement $u_o$ à `0` et ramène $\sigma$ à son plancher (`~0,65` pt).

### 2.2 Lois leptokurtiques sur le résidu réduit $Z = e / \sigma(o, \Delta e)$ (Choix A)

Deux lois paramétriques sont ajustées par Maximum de Vraisemblance (`BFGS`) sur $z_i$ :

1. **Choix A1 — Loi de Laplace Asymétrique $\mathcal{AL}(\kappa, \mu, s)$** :
   $$p_{\text{AL}}(z) = \frac{\kappa}{s\,(1 + \kappa^2)} \begin{cases} \exp\!\left(-\dfrac{\kappa\,(z - \mu)}{s}\right) & \text{si } z \ge \mu \\[6pt] \exp\!\left(\dfrac{z - \mu}{\kappa\,s}\right) & \text{si } z < \mu \end{cases}$$
   - Sur `100 %` des paires : $\kappa = 0{,}98$ (quasi symétrique), $\mu = 0{,}049$, $s = 0{,}572$.
   - Couverture empirique de la borne basse à `95 %` : **`94,3 %`** (`94,5 %` avec filtre causal `soh_last_cu > 80 %`).

2. **Choix A2 — Loi de Student-$t$ $\mathcal{T}(\nu, \mu, s)$** :
   $$p_t(z) = \frac{\Gamma\!\left(\frac{\nu+1}{2}\right)}{\sqrt{\nu\pi}\,s\,\Gamma\!\left(\frac{\nu}{2}\right)} \left(1 + \frac{1}{\nu}\left(\frac{z - \mu}{s}\right)^2\right)^{-\frac{\nu+1}{2}}$$
   - Sur `100 %` des paires : $\nu = 1{,}80$, $\mu = 0{,}074$, $s = 0{,}301$ (capture les ailes extrêmes jusqu'à `z = ±10`).

---

## 3. Calcul de la Bande de Confiance, de la Survie $S(\Delta e)$ et de la RUL de Sécurité

Pour une loi $Z$ de fonction de répartition $F_Z$ et de fonction de survie $\bar{F}_Z = 1 - F_Z$ :

- **Courbe de survie au-dessus du seuil critique (`80 %`)** :
  $$S(\Delta e) = \mathbb{P}\big(\text{SoH}_{\text{vrai}}(\Delta e) > 80\big) = \bar{F}_Z\!\left(\frac{80 - \hat{s}(\Delta e)}{\sigma(o, \Delta e)}\right)$$
- **Bande de confiance $[5\,\% - 95\,\%]$ sur la trajectoire de SoH** :
  $$\text{SoH}_{\text{bas}}(\Delta e) = \hat{s}(\Delta e) + F_Z^{-1}(0{,}05)\,\sigma(o, \Delta e), \qquad \text{SoH}_{\text{haut}}(\Delta e) = \hat{s}(\Delta e) + F_Z^{-1}(0{,}95)\,\sigma(o, \Delta e)$$
  Pour Laplace Asymétrique ($\kappa = 0{,}98, \mu = 0{,}049, s = 0{,}572$), l'intégration analytique donne :
  $$q_{0,05} = \mu + s\,\kappa \ln\!\left(0{,}05\,\frac{1+\kappa^2}{\kappa^2}\right) = -1{,}23, \qquad q_{0,95} = \mu - \frac{s}{\kappa}\ln\!\big(0{,}05\,(1+\kappa^2)\big) = +1{,}41$$
- **Décision « Go / No-Go » avant un vol de $\Delta e_{\text{vol}}$ cycles** : vol autorisé si $S(\Delta e_{\text{vol}}) \ge 0{,}95$.
- **RUL de sécurité à $95\,\%$** : premier horizon $\Delta e$ où $S(\Delta e) \le 0{,}95$ (c'est-à-dire où $\text{SoH}_{\text{bas}}(\Delta e)$ franchit `80 %`).

---

## 4. Figures générées

| Figure | Description |
|---|---|
| ![](figures_rul_hybrid/16_choix_A_histogram_qq_causal_cu80.png) | Histogramme log et Q-Q plot avec filtre causal d'origine `soh_last_cu > 80 %` (`1 699 402` paires) |
| ![](figures_rul_hybrid/17_choix_A_histogram_qq_no_filter.png) | Histogramme log et Q-Q plot **sans aucun filtre** (`2 131 430` paires, 100 %) |
| ![](figures_rul_hybrid/18_gonogo_et_rul_securite_nouveau_modele.png) | Application sur `cell_47ec3138ea08449d` : bande `[5% – 95%]`, décision Go / No-Go et RUL de sécurité 95 % (`402` cycles vs vraie RUL `425` cycles, alors que le déterministe seul surestimait à `453` cycles) |
| ![](figures_rul_hybrid/19_comparaison_gaussienne_initiale_vs_nouveau.png) | Comparaison directe avec l'hypothèse Gaussienne initiale ($\sigma = 2{,}47 - 0{,}00046\,\Delta e$) : disparition du saut initial artificiel de `±4,1 pts` et gain de `+19 cycles` d'exploitation utile |

---

## 5. Reproduction complète

Depuis la racine du dépôt (une fois `experiments/rul_hybrid/cv_residuals.parquet` généré par `python -m src.rul.hybrid predict`) :

```bash
python -m src.rul.residual_choice_a
```
Les paramètres et métriques hors-échantillon sont sauvegardés dans [`experiments/rul_hybrid/residual_choice_a_params.json`](../experiments/rul_hybrid/residual_choice_a_params.json).
