r"""
Figures, tableaux et chiffres du chapitre 3 du mémoire.

Produit :
  - figures/fig3_*.pdf           : figures 3.1 à 3.7 ;
  - tableaux/tab3_*.tex          : tableaux 3.3, 3.4, 3.5 et 3.8 (corps du tableau LaTeX) ;
  - tableaux/resultats_ch3.txt   : chiffres cités dans le texte (dont les tableaux 3.6 et 3.7).

Usage (depuis la racine du dépôt) : python scripts/figures_chapitre3.py [fichier_csv]
Par défaut, le fichier NASA POWER du dossier data/ est utilisé.

Le modèle, les paramètres saisonniers et leurs sources sont ceux de parametres_v2.py.
"""
import sys, os, datetime
import numpy as np
import pandas as pd
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import parametres_v2 as pv

plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
VIRG = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))
SAISONS, DUREE, NOMS = pv.SAISONS, pv.DUREE, pv.NOMS
O_C = pv.O_C
LIGNES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
# Couleurs (palette catégorielle validée daltonisme ; chaque variable garde sa couleur partout)
COL = {"O": "#257de0", "L": "#f47230", "A": "#00b894"}
CAT = ["#257de0", "#f47230", "#00b894"]          # trois cas comparés
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]  # intensité croissante (un seul bleu)
CRIT = "#dc3c3d"                                   # seuil critique
FOND = ["#eef5fb", "#fbf1e4", "#eaf5ea", "#f2eef8"]  # fonds des saisons


def fr(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def axes_fr(ax):
    ax.xaxis.set_major_formatter(VIRG); ax.yaxis.set_major_formatter(VIRG)


# ----------------------------------------------------------------------------- modèle
def rhs(q, il):
    def f(X):
        O, L, A = X
        return np.array([q["k2"] * (q["Os"] - O) + (q["p"] - q["r"]) * A - pv.A_STO * q["kd"] * L,
                         il + pv.ETA * q["m"] * A - q["kd"] * L,
                         (q["mu"] - q["m"]) * A])
    return f


def rk4_constant(q, X0, T, dt):
    """RK4 à paramètres constants ; renvoie t et X."""
    n = int(round(T / dt)); X = np.array(X0, float); f = rhs(q, q["IL"])
    tt, XX = [0.0], [X.copy()]
    for i in range(n):
        k1 = f(X); k2 = f(X + dt / 2 * k1); k3 = f(X + dt / 2 * k2); k4 = f(X + dt * k3)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); tt.append((i + 1) * dt); XX.append(X.copy())
    return np.array(tt), np.array(XX)


def exacte(q, X0, t):
    """Solution exacte du système linéaire X' = MX + B par exponentielle de matrice (système augmenté)."""
    M = np.array([[-q["k2"], -pv.A_STO * q["kd"], q["p"] - q["r"]],
                  [0.0, -q["kd"], pv.ETA * q["m"]],
                  [0.0, 0.0, q["mu"] - q["m"]]])
    B = np.array([q["k2"] * q["Os"], q["IL"], 0.0])
    Mt = np.zeros((4, 4)); Mt[:3, :3] = M; Mt[:3, 3] = B
    Y0 = np.append(np.array(X0, float), 1.0)
    return np.array([(expm(Mt * ti) @ Y0)[:3] for ti in t])


def cycle(P, pic=pv.PIC_IL, annees=2, dt=0.02, X0=pv.X0):
    """Cycle saisonnier (identique à parametres_v2.simuler, avec pic modifiable)."""
    X = np.array(X0, float); out = []
    for a in range(annees):
        jour = 0.0
        for s in SAISONS:
            q = P[s]
            def f(t, X):
                il = q["IL"] + (pic * np.exp(-(t - pv.T0_PIC) / pv.TAU_PIC) if s == "lessivage" and t >= pv.T0_PIC else 0.0)
                return rhs(q, il)(X)
            for i in range(int(round(DUREE[s] / dt))):
                t = i * dt
                k1 = f(t, X); k2 = f(t + dt / 2, X + dt / 2 * k1)
                k3 = f(t + dt / 2, X + dt / 2 * k2); k4 = f(t + dt, X + dt * k3)
                X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                if a == annees - 1:
                    O, L, A = X
                    g = q["k2"] * q["Os"] + (q["p"] - q["r"]) * A - pv.A_STO * q["kd"] * L
                    out.append((jour + t + dt, s, O, L, A, g))
            jour += DUREE[s]
    return pd.DataFrame(out, columns=["jour", "saison", "O", "L", "A", "g"])


def date_cycle(j):
    return (datetime.date(2025, 11, 1) + datetime.timedelta(days=float(j))).strftime("%d/%m")


def indicateurs(res):
    i = res.O.idxmin()
    return dict(Omin=res.O[i], jour=res.jour[i], date=date_cycle(res.jour[i]),
                sous=(res.O < O_C).sum() * (res.jour.iloc[1] - res.jour.iloc[0]))


def decor_saisons(ax, ymax):
    d = np.cumsum([0] + [DUREE[s] for s in SAISONS])
    for k, s in enumerate(SAISONS):
        ax.axvspan(d[k], d[k + 1], color=FOND[k], zorder=0)
        ax.text((d[k] + d[k + 1]) / 2, ymax * 0.97, {"fraiche": "Sèche fraîche", "chaude": "Sèche chaude", "lessivage": "Lessivage", "pluies": "Pluies"}[s], ha="center", va="top", fontsize=7.5)
    mois = ["nov", "déc", "jan", "fév", "mar", "avr", "mai", "juin", "juil", "août", "sept", "oct"]
    b = np.cumsum([0, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31])
    ax.set_xticks((b[:-1] + b[1:]) / 2, mois); ax.set_xlim(0, 365)
    return b, mois


# ----------------------------------------------------------------------------- programme
def main(csv=pv.CSV_DEFAUT):
    figs, tabs = pv.DOSSIER_FIGURES, pv.DOSSIER_TABLEAUX
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    R = []                                            # lignes de resultats_ch3.txt
    stats, debut = pv.climat(csv)
    P = pv.parametres(stats)

    # --- scénario de référence (paramètres constants) ---
    V_ref, T_ref, H_ref = 2.8, 28, 4.0
    q = dict(T=T_ref, Os=pv.o_sat(T_ref), k2=0.362 * np.sqrt(V_ref) / H_ref,
             kd=pv.KD20 * pv.THETA ** (T_ref - 20), IL=0.8, p=0.5, r=pv.R, m=pv.M, mu=pv.M)
    A0 = pv.X0[2]
    Ls = (q["IL"] + pv.ETA * q["m"] * A0) / q["kd"]
    Os_ = q["Os"] + ((q["p"] - q["r"]) * A0 - pv.A_STO * q["kd"] * Ls) / q["k2"]
    Lmax = max(pv.X0[1], Ls)
    Oinf = q["Os"] - (max(q["r"] - q["p"], 0) * A0 + pv.A_STO * q["kd"] * Lmax) / q["k2"]
    R += ["SCÉNARIO DE RÉFÉRENCE",
          f"  V={V_ref} m/s, T={T_ref} °C, H={H_ref} m -> k2={q['k2']:.3f} j-1, Os={q['Os']:.2f} mg/L, kd={q['kd']:.3f} j-1",
          f"  L*={Ls:.2f} mg/L ; O*={Os_:.2f} mg/L ; Lmax={Lmax:.2f} ; O_inf={Oinf:.2f}",
          f"  condition (éq. 2.38) : k2*Os={q['k2']*q['Os']:.2f} >= a*kd*Lmax={pv.A_STO*q['kd']*Lmax:.2f}"]

    # Figure 3.1 et tableau 3.4 : ordre de convergence de RK4
    Tc = 60.0
    dts = [1.0, 0.5, 0.25, 0.1, 0.05]
    err = []
    for dt in dts:
        t, X = rk4_constant(q, pv.X0, Tc, dt)
        Xe = exacte(q, pv.X0, t)
        err.append(np.max(np.abs(X - Xe)))
    pente = np.polyfit(np.log(dts), np.log(err), 1)[0]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.loglog(dts, err, "o-", color=COL["O"], label="Erreur RK4")
    ax.loglog(dts, err[0] * (np.array(dts) / dts[0]) ** 4, "--", color="grey", lw=0.9, label="Pente 4 (référence)")
    ax.set_xlabel(r"Pas de temps $\Delta t$ (j)"); ax.set_ylabel(r"Erreur maximale (mg/L)")
    ax.legend(); ax.grid(True, which="both", lw=0.3)
    fig.savefig(f"{figs}/fig3_convergence.pdf"); plt.close(fig)
    R += ["", "CONVERGENCE (référence, [0, 60] j, erreur max sur les 3 variables)"]
    for dt, e in zip(dts, err):
        R.append(f"  dt={dt:<5} erreur={e:.3e}")
    R.append(f"  ordre observé (pente log-log) = {pente:.2f}")
    with open(f"{tabs}/tab3_convergence.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\\begin{tabular}{|c|c|c|}\n\\hline\n$\\Delta t$ (j) & Erreur maximale (mg/L) & Ordre observé \\\\\n\\hline\n")
        for k, (dt, e) in enumerate(zip(dts, err)):
            o = "--" if k == 0 else fr(np.log(err[k - 1] / e) / np.log(dts[k - 1] / dt))
            mant, ex = f"{e:.2e}".split("e")
            fh.write(f"{fr(dt, 2) if dt < 1 else '1'} & ${mant.replace('.', '{,}')}\\times 10^{{{int(ex)}}}$ & {o} \\\\\n\\hline\n")
        fh.write("\\end{tabular}\n")

    # Figure 3.2 : scénario de référence
    t, X = rk4_constant(q, pv.X0, 60, 0.02)
    fig, axs = plt.subplots(3, 1, figsize=(6, 6.2), sharex=True)
    for ax, k, nom, eq in zip(axs, range(3), ["$O$ (mg/L)", "$L$ (mg/L)", "$A$ (mg/L)"], [Os_, Ls, A0]):
        ax.plot(t, X[:, k], "-", color=COL["OLA"[k]], lw=1.8, zorder=3)
        ax.axhline(eq, color="grey", ls="--", lw=0.9, label="Équilibre")
        ax.set_ylabel(nom); axes_fr(ax); ax.legend(loc="lower right")
    axs[-1].set_xlabel("Temps (j)")
    fig.savefig(f"{figs}/fig3_reference.pdf"); plt.close(fig)
    R.append(f"  référence à t=60 j : O={X[-1,0]:.2f}, L={X[-1,1]:.2f}, A={X[-1,2]:.2f}")

    # --- cycle annuel ---
    res = cycle(P)
    ind = indicateurs(res)
    b = np.cumsum([0, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31])
    mois = ["nov", "dec", "jan", "fev", "mar", "avr", "mai", "juin", "juil", "aout", "sept", "oct"]
    res["mois"] = pd.cut(res.jour, b, labels=mois, right=True)
    mens = res.groupby("mois", observed=False)[["O", "L", "A"]].mean()
    R += ["", "CYCLE ANNUEL (2e année, début 1er novembre)",
          f"  début du premier lessivage (NASA POWER) : {', '.join(str(x) for x in debut)}",
          f"  O_min = {ind['Omin']:.2f} mg/L le {ind['date']} ; {ind['sous']:.0f} j sous {O_C} mg/L",
          f"  min L = {res.L.min():.2f} ; max L = {res.L.max():.2f} ; min A = {res.A.min():.2f} ; max A = {res.A.max():.2f} ; min g = {res.g.min():.2f}",
          "  moyennes mensuelles de O : " + " ".join(f"{m}={v:.2f}" for m, v in mens.O.items())]
    for s in SAISONS:
        r_ = res[res.saison == s]; qq = P[s]
        lhs = qq["k2"] * qq["Os"]; rh = max(qq["r"] - qq["p"], 0) * r_.A.max() + pv.A_STO * qq["kd"] * r_.L.max()
        R.append(f"  {s:10s} O moy={r_.O.mean():.2f} min={r_.O.min():.2f} | (éq. 2.38) {lhs:.2f} >= {rh:.2f} : {lhs >= rh} | min g={r_.g.min():.2f}")
    # robustesse au pas de temps
    for dt in [0.1, 0.05]:
        r2 = indicateurs(cycle(P, dt=dt))
        R.append(f"  dt={dt} : O_min={r2['Omin']:.3f} le {r2['date']}")
    R.append(f"  dt=0.02 : O_min={ind['Omin']:.3f}")
    R += ["  comparaison aux observations :"]
    for nom, vals in pv.OBS:
        for m_, v in vals.items():
            R.append(f"    {nom:22s} {m_:5s} observé {v:.2f} | simulé {mens.loc[m_, 'O']:.2f}")

    # Figure 3.3 : O sur un an
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bb, _ = decor_saisons(ax, 9.2)
    ax.plot(res.jour, res.O, "-", color=COL["O"], lw=1.8, label="$O$ simulé")
    ax.plot(res.jour, res.saison.map({s: P[s]["Os"] for s in SAISONS}), color="grey", ls="--", lw=1, label="$O_s$")
    ax.axhline(O_C, color=CRIT, ls=":", lw=1.2, label=f"Seuil $O_c$ = {fr(O_C, 0)} mg/L")
    centre = {m_: (b[k] + b[k + 1]) / 2 for k, m_ in enumerate(mois)}
    for (nom, vals), mk in zip(pv.OBS, ["o", "s"]):
        ax.plot([centre[m_] for m_ in vals], list(vals.values()), mk, color="black", mfc="white", label=nom.replace("Tapsoba 2016", "Mesures [Tapsoba]").replace("DRE 2024", "Mesure DRE"))
    ax.set_ylim(0, 9.3); ax.set_ylabel("Oxygène dissous (mg/L)"); ax.yaxis.set_major_formatter(VIRG)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.savefig(f"{figs}/fig3_cycle_O.pdf"); plt.close(fig)

    # Figure 3.4 : L et A sur un an
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True)
    for ax, col, nom, ym in zip(axs, ["L", "A"], ["$L$ (mg/L)", "$A$ (mg/L)"], [7.5, 3.3]):
        decor_saisons(ax, ym); ax.plot(res.jour, res[col], "-", color=COL[col], lw=1.6)
        ax.set_ylim(0, ym); ax.set_ylabel(nom); ax.yaxis.set_major_formatter(VIRG)
    fig.savefig(f"{figs}/fig3_cycle_LA.pdf"); plt.close(fig)

    # Figure 3.5 : rôle de mu - m (référence)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    R += ["", "EFFET DE mu - m (référence, 90 j)"]
    for k, dm in enumerate([-0.01, 0.0, 0.01]):
        qq = dict(q); qq["mu"] = q["m"] + dm
        t, X = rk4_constant(qq, pv.X0, 90, 0.05)
        lab = f"$\\mu-m$ = {fr(dm, 2)}"
        axs[0].plot(t, X[:, 2], color=CAT[k], ls=LIGNES[k], lw=1.6, label=lab)
        axs[1].plot(t, X[:, 0], color=CAT[k], ls=LIGNES[k], lw=1.6, label=lab)
        R.append(f"  mu-m={dm:+.2f} : A(90)={X[-1,2]:.2f}, O(90)={X[-1,0]:.2f}, min O={X[:,0].min():.2f}")
    axs[0].set_ylabel("$A$ (mg/L)"); axs[1].set_ylabel("$O$ (mg/L)")
    for ax in axs:
        ax.set_xlabel("Temps (j)"); axes_fr(ax)
    axs[0].legend()
    fig.tight_layout(); fig.savefig(f"{figs}/fig3_mu_m.pdf"); plt.close(fig)

    # Figure 3.7 : intensité de l'impulsion de lessivage
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    R += ["", "EFFET DE L'IMPULSION DE LESSIVAGE (pic de I_L)"]
    for k, pic in enumerate([0.0, 0.4, 0.8, 1.2, 1.6]):
        r_ = cycle(P, pic=pic, dt=0.05); i_ = indicateurs(r_)
        sel = (r_.jour >= 190) & (r_.jour <= 300)
        ax.plot(r_.jour[sel], r_.O[sel], color=SEQ[k], ls=LIGNES[k], lw=1.6,
                label=f"pic = {fr(pic, 1)} mg/(L·j)")
        R.append(f"  pic={pic:.1f} : O_min={i_['Omin']:.2f} le {i_['date']} ; {i_['sous']:.0f} j sous {O_C}")
    ax.axhline(O_C, color=CRIT, ls=":", lw=1.2)
    ax.axvline(212 + pv.T0_PIC, color="grey", lw=0.8)
    ax.text(212 + pv.T0_PIC + 1, 7.2, "5 juin", fontsize=8, color="grey")
    ax.set_xticks([196, 212, 227, 243, 258, 273, 289], ["15/05", "01/06", "16/06", "02/07", "17/07", "01/08", "17/08"])
    ax.set_ylim(0, 8); ax.set_ylabel("$O$ (mg/L)"); ax.yaxis.set_major_formatter(VIRG); ax.legend(loc="lower right")
    fig.savefig(f"{figs}/fig3_impulsion.pdf"); plt.close(fig)

    # Tableau 3.8 et figure 3.6 : sensibilité (+/- 20 %, T +/- 2 °C)
    def variante(fn):
        PP = {s: dict(P[s]) for s in SAISONS}; extra = {}
        fn(PP, extra)
        return indicateurs(cycle(PP, pic=extra.get("pic", pv.PIC_IL), dt=0.05))

    def maj_T(dT):
        def f(PP, _):
            for s in SAISONS:
                T = PP[s]["T"] + dT
                PP[s].update(T=T, Os=pv.o_sat(T), kd=pv.KD20 * pv.THETA ** (T - 20))
        return f

    def facteur(cle, c):
        def f(PP, extra):
            if cle == "pic":
                extra["pic"] = pv.PIC_IL * c; return
            for s in SAISONS:
                if cle == "m":
                    d = PP[s]["mu"] - PP[s]["m"]; PP[s]["m"] *= c; PP[s]["mu"] = PP[s]["m"] + d
                else:
                    PP[s][cle] *= c
        return f

    base = indicateurs(cycle(P, dt=0.05))
    lignes = [("Apport organique de base $I_L$", "IL"), ("Pic du premier lessivage", "pic"),
              ("Réaération $k_2$", "k2"), ("Dégradation $k_d$", "kd"),
              ("Production $p$", "p"), ("Respiration $r$", "r"), ("Mortalité $m$", "m")]
    tab = []
    for nom, cle in lignes:
        lo, hi = variante(facteur(cle, 0.8)), variante(facteur(cle, 1.2))
        tab.append((nom, "$\\pm 20~\\%$", lo, hi))
    lo, hi = variante(maj_T(-2)), variante(maj_T(+2))
    tab.append(("Température de l'eau $T$", "$\\pm 2~^\\circ$C", lo, hi))
    R += ["", "SENSIBILITÉ (référence : O_min={:.2f} le {}, {:.0f} j sous seuil)".format(base["Omin"], base["date"], base["sous"])]
    with open(f"{tabs}/tab3_sensibilite.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\\begin{tabular}{|l|c|c|c|c|c|}\n\\hline\n"
                 "\\textbf{Paramètre} & \\textbf{Variation} & \\multicolumn{2}{c|}{$\\min O$ (mg/L)} & "
                 "\\multicolumn{2}{c|}{Jours sous $O_c$} \\\\\n\\cline{3-6}\n"
                 " & & baisse & hausse & baisse & hausse \\\\\n\\hline\n")
        fh.write(f"Valeurs de base & -- & \\multicolumn{{2}}{{c|}}{{{fr(base['Omin'])}}} & \\multicolumn{{2}}{{c|}}{{{base['sous']:.0f}}} \\\\\n\\hline\n")
        for nom, var, lo, hi in tab:
            fh.write(f"{nom} & {var} & {fr(lo['Omin'])} & {fr(hi['Omin'])} & {lo['sous']:.0f} & {hi['sous']:.0f} \\\\\n\\hline\n")
            R.append(f"  {nom:35s} baisse: O_min={lo['Omin']:.2f} ({lo['sous']:.0f} j) | hausse: O_min={hi['Omin']:.2f} ({hi['sous']:.0f} j)")
        fh.write("\\end{tabular}\n")

    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    cs = np.linspace(0.8, 1.4, 7)
    om = [variante(facteur("k2", c))["Omin"] for c in cs]
    axs[0].plot(cs, om, "o-", color=COL["O"], ms=4); axs[0].axhline(O_C, color=CRIT, ls=":")
    axs[0].set_xlabel("Facteur multiplicatif sur $k_2$"); axs[0].set_ylabel(r"$\min O$ (mg/L)")
    dTs = np.arange(-3, 3.1, 1)
    om2 = [variante(maj_T(d))["Omin"] for d in dTs]
    axs[1].plot(dTs, om2, "o-", color=COL["L"], ms=4); axs[1].axhline(O_C, color=CRIT, ls=":")
    axs[1].set_xlabel(r"Écart de température $\Delta T$ ($^\circ$C)"); axs[1].set_ylabel(r"$\min O$ (mg/L)")
    for ax in axs:
        axes_fr(ax)
    fig.tight_layout(); fig.savefig(f"{figs}/fig3_sensibilite_k2_T.pdf"); plt.close(fig)
    R += ["  min O selon facteur k2 : " + ", ".join(f"{c:.1f}->{o:.2f}" for c, o in zip(cs, om)),
          "  min O selon dT : " + ", ".join(f"{d:+.0f}->{o:.2f}" for d, o in zip(dTs, om2))]

    # Tableaux 3.3 (paramètres saisonniers) et 3.5 (minima)
    with open(f"{tabs}/tab3_saisons.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\\begin{tabular}{|l|c|c|c|c|c|c|c|c|c|c|}\n\\hline\n"
                 "\\textbf{Période} & Durée & $T$ & $O_s$ & $V$ & $H$ & $k_2$ & $k_d$ & $I_L$ & $p$ & $\\mu-m$ \\\\\n"
                 " & (j) & ($^\\circ$C) & (mg/L) & (m/s) & (m) & (j$^{-1}$) & (j$^{-1}$) & (mg/L/j) & (mg/mg/j) & (j$^{-1}$) \\\\\n\\hline\n")
        for s in SAISONS:
            qq = P[s]
            il = fr(qq["IL"], 1) + ("$^{*}$" if s == "lessivage" else "")
            fh.write(f"{NOMS[s]} & {DUREE[s]} & {qq['T']} & {fr(qq['Os'])} & {fr(qq['V'])} & {fr(qq['H'],1)} & "
                     f"{fr(qq['k2'],3)} & {fr(qq['kd'],3)} & {il} & {fr(qq['p'],1)} & ${fr(qq['mu']-qq['m'],4).replace(',', '{,}')}$ \\\\\n\\hline\n")
        fh.write("\\end{tabular}\n")
    with open(f"{tabs}/tab3_minima.tex", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\\begin{tabular}{|c|c|c|c|}\n\\hline\n$\\min O$ (mg/L) & $\\min L$ (mg/L) & $\\min A$ (mg/L) & $\\min g(t)$ (mg/L/j) \\\\\n\\hline\n")
        fh.write(f"{fr(res.O.min())} & {fr(res.L.min())} & {fr(res.A.min())} & {fr(res.g.min())} \\\\\n\\hline\n\\end{{tabular}}\n")

    with open(f"{tabs}/resultats_ch3.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else pv.CSV_DEFAUT)
