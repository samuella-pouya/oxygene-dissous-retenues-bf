"""
Paramètres saisonniers du modèle (O, L, A) et simulation de contrôle du cycle annuel.

Produit :
  - à l'écran : moyennes climatiques saisonnières (tableau 3.1 du mémoire), date du premier
    lessivage, paramètres par saison, moyennes mensuelles simulées, comparaison aux observations ;
  - figures/controle_parametres_v2.png : figure de contrôle du cycle annuel de O ;
  - tableaux/parametres_v2.csv         : paramètres par saison.

Usage (depuis la racine du dépôt) : python scripts/parametres_v2.py [fichier_csv]
Par défaut, le fichier NASA POWER du dossier data/ est utilisé.

Sources des relations utilisées
- Vent, température de l'air, pluie : NASA POWER (MERRA-2), 12,39 N ; 1,51 W, 2020-2024.
- k2 = K_L / H avec K_L = 0,362 V^(1/2) (m/j), formule de Banks (1975), Bowie et al. (1985), tab. 3-11, p. 130.
- O_s : Bowie et al. (1985), tab. 3-1, éq. (3-6), p. 91, avec correction d'altitude (284,2 m, Tapsoba et al. 2016).
- k_d = k_d20 * 1,047^(T-20), Bowie et al. (1985), §3.3, p. 141.
- H : plage 2,8 - 4,9 m déduite de la bathymétrie PAEA (2023), tab. 19, p. 106-107.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DEFAUT = os.path.join(RACINE, "data", "POWER_Point_Daily_20200101_20241231_012d39N_001d51W_LST.csv")
DOSSIER_FIGURES = os.path.join(RACINE, "figures")
DOSSIER_TABLEAUX = os.path.join(RACINE, "tableaux")

SAISONS = ["fraiche", "chaude", "lessivage", "pluies"]          # le cycle commence le 1er novembre
NOMS = {"fraiche": "Sèche fraîche", "chaude": "Sèche chaude",
        "lessivage": "Premier lessivage", "pluies": "Pleine saison des pluies"}
MOIS = {"fraiche": [11, 12, 1, 2], "chaude": [3, 4, 5], "lessivage": [6, 7], "pluies": [8, 9, 10]}
DUREE = {"fraiche": 120, "chaude": 92, "lessivage": 61, "pluies": 92}

# --- Hypothèses de modélisation (valeurs synthétiques plausibles, non mesurées) ----------
T_EAU = {"fraiche": 24, "chaude": 31, "lessivage": 29, "pluies": 28}   # °C, cohérent avec Tapsoba 2016 et DRE 2024
H = {"fraiche": 4.4, "chaude": 3.4, "lessivage": 3.0, "pluies": 4.5}   # m, dans la plage bathymétrique 2,8-4,9 m
IL = {"fraiche": 0.8, "chaude": 0.8, "lessivage": 1.0, "pluies": 1.0}  # mg DBO/(L.j) : saison sèche < ruissellement
PIC_IL, T0_PIC, TAU_PIC = 0.8, 4.0, 10.0   # impulsion du premier lessivage : +0,8 mg/(L.j) au 5 juin, décroissance 10 j
P_PROD = {"fraiche": 0.5, "chaude": 0.5, "lessivage": 0.3, "pluies": 0.5}  # production réduite par la turbidité
R, A_STO, ETA, M = 0.15, 1.0, 0.5, 0.10       # respiration, stœchiométrie, conversion, mortalité (Bowie : 0,003-0,17)
DMU = {"fraiche": -0.008, "chaude": 0.006, "lessivage": 0.012, "pluies": -0.324 / 92}  # somme (mu-m)*durée = 0
KD20, THETA = 0.16, 1.047
ALTITUDE_M = 284.2
X0 = (6.5, 3.0, 2.0)
O_C = 3.0   # seuil critique (Kaboré et al. 2024, p. 41)

# Observations pour la comparaison (moyennes mensuelles)
OBS = [("Tapsoba 2016 (7 h)", {"sept": 5.65, "oct": 3.88, "nov": 4.17, "dec": 5.57}),
       ("DRE 2024 (mai-juin)", {"mai": 6.84})]


def o_sat(T):
    """Concentration à saturation (mg/L), Bowie et al. 1985, éq. (3-6), altitude E en pieds."""
    E = ALTITUDE_M * 3.28084
    return (14.62 - 0.3898 * T + 0.006969 * T**2 - 5.897e-5 * T**3) * (1 - 6.97e-6 * E) ** 5.167


def climat(csv):
    d = pd.read_csv(csv, skiprows=11)
    d = d.replace(-999, np.nan)
    d["date"] = pd.to_datetime(d.YEAR.astype(str), format="%Y") + pd.to_timedelta(d.DOY - 1, unit="D")
    d["mois"] = d.date.dt.month
    stats = {s: d[d.mois.isin(m)][["WS10M", "T2M", "PRECTOTCORR"]].mean() for s, m in MOIS.items()}
    debut = []
    for y, g in d.groupby("YEAR"):
        g = g[g.date >= f"{y}-04-01"]
        debut.append(g[g.PRECTOTCORR >= 20].date.iloc[0].date())
    return stats, debut


def parametres(stats):
    P = {}
    for s in SAISONS:
        V = stats[s]["WS10M"]
        P[s] = dict(V=V, T=T_EAU[s], H=H[s], Os=o_sat(T_EAU[s]), k2=0.362 * np.sqrt(V) / H[s],
                    kd=KD20 * THETA ** (T_EAU[s] - 20), IL=IL[s], p=P_PROD[s],
                    mu=M + DMU[s], m=M, r=R)
    return P


def simuler(P, annees=2, dt=0.02):
    X = np.array(X0, float)
    sortie = []
    for a in range(annees):
        jour = 0.0
        for s in SAISONS:
            q = P[s]

            def f(t, X):
                il = q["IL"] + (PIC_IL * np.exp(-(t - T0_PIC) / TAU_PIC) if s == "lessivage" and t >= T0_PIC else 0.0)
                O, L, A = X
                return np.array([q["k2"] * (q["Os"] - O) + (q["p"] - q["r"]) * A - A_STO * q["kd"] * L,
                                 il + ETA * q["m"] * A - q["kd"] * L,
                                 (q["mu"] - q["m"]) * A])

            for i in range(int(round(DUREE[s] / dt))):
                t = i * dt
                k1 = f(t, X); k2 = f(t + dt / 2, X + dt / 2 * k1)
                k3 = f(t + dt / 2, X + dt / 2 * k2); k4 = f(t + dt, X + dt * k3)
                X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if a == annees - 1:     # la 1re année sert de mise en route
                    sortie.append((jour + t + dt, s, *X))
            jour += DUREE[s]
    return pd.DataFrame(sortie, columns=["jour", "saison", "O", "L", "A"])


def main(csv=CSV_DEFAUT):
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    os.makedirs(DOSSIER_TABLEAUX, exist_ok=True)
    stats, debut = climat(csv)
    P = parametres(stats)
    res = simuler(P)

    print("Moyennes climatiques saisonnières (vent à 10 m en m/s, T air en °C, pluie en mm/j)")
    print(pd.DataFrame(stats).T.rename(index=NOMS).round(2).to_string())
    print("Début du premier lessivage (1er jour >= 20 mm après le 1er avril) :", debut)
    print("\nParamètres par saison")
    tab = pd.DataFrame(P).T[["V", "T", "H", "Os", "k2", "kd", "IL", "p", "mu", "m", "r"]]
    print(tab.round(3).to_string())

    mois = ["nov", "dec", "jan", "fev", "mar", "avr", "mai", "juin", "juil", "aout", "sept", "oct"]
    bornes = np.cumsum([0, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31])
    res["mois"] = pd.cut(res.jour, bornes, labels=mois, right=True)
    mens = res.groupby("mois", observed=False)[["O", "L", "A"]].mean()
    print("\nMoyennes mensuelles simulées\n", mens.round(2).to_string())

    i = res.O.idxmin()
    sous = (res.O < O_C).sum() * 0.02
    print(f"\nO_min = {res.O[i]:.2f} mg/L au jour {res.jour[i]:.0f} du cycle (1er nov. = jour 0)"
          f" ; durée sous {O_C} mg/L : {sous:.0f} j ; min A = {res.A.min():.2f} ; L_max = {res.L.max():.2f}")

    print("\nCondition suffisante de positivité (éq. 2.38) : k2*Os >= (r-p)+ A_max + a kd L_max")
    for s in SAISONS:
        q, r_ = P[s], res[res.saison == s]
        g, d_ = q["k2"] * q["Os"], max(q["r"] - q["p"], 0) * r_.A.max() + A_STO * q["kd"] * r_.L.max()
        print(f"  {s:10s} {g:.2f} >= {d_:.2f} : {'oui' if g >= d_ else 'NON (O reste positif : vérifié numériquement)'}"
              f" ; min O = {r_.O.min():.2f}")

    print("\nComparaison avec les observations")
    for nom, vals in OBS:
        for m_, v in vals.items():
            print(f"  {nom:22s} {m_:5s} observé {v:.2f} | simulé {mens.loc[m_, 'O']:.2f}")

    # Figure de contrôle
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(res.jour, res.O, color="#1f4e79", lw=1.6, label="O simulé")
    os_t = res.saison.map({s: P[s]["Os"] for s in SAISONS})
    ax.plot(res.jour, os_t, "--", color="grey", lw=1, label="O$_s$")
    ax.axhline(O_C, color="#b22222", lw=1, ls=":", label=f"Seuil O$_c$ = {O_C:g} mg/L")
    centre = {m_: (bornes[k] + bornes[k + 1]) / 2 for k, m_ in enumerate(mois)}
    for (nom, vals), mk in zip(OBS, ["o", "s"]):
        ax.plot([centre[m_] for m_ in vals], list(vals.values()), mk, color="black", mfc="white", label=nom)
    debut_s = np.cumsum([0] + [DUREE[s] for s in SAISONS])
    for k, s in enumerate(SAISONS):
        ax.axvspan(debut_s[k], debut_s[k + 1], color=["#e8eef5", "#f5ece3", "#eaf2e6", "#e6eef2"][k], zorder=0)
        ax.text((debut_s[k] + debut_s[k + 1]) / 2, 0.3, NOMS[s], ha="center", fontsize=8)
    ax.set_xticks([centre[m_] for m_ in mois], mois)
    ax.set_ylim(0, 9); ax.set_xlim(0, 365)
    ax.set_ylabel("Oxygène dissous (mg/L)")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(DOSSIER_FIGURES, "controle_parametres_v2.png"), dpi=160)
    tab.round(3).to_csv(os.path.join(DOSSIER_TABLEAUX, "parametres_v2.csv"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CSV_DEFAUT)
