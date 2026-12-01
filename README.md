# Oxygène dissous dans les retenues d'eau au Burkina Faso

Scripts de simulation du mémoire de Master :

> **Modélisation mathématique et simulation numérique de la dynamique saisonnière de l'oxygène dissous dans les retenues d'eau au Burkina Faso : application au barrage n° 3 de Ouagadougou**

Samuelle Pamela POUYA. Master de mathématiques appliquées, Université Joseph KI-ZERBO, Centre Universitaire de Kaya, 2025–2026.

## Le modèle

Le modèle couple trois variables d'état : l'oxygène dissous $O$, la matière organique biodégradable $L$ et la biomasse phytoplanctonique $A$.
Le système différentiel est linéaire, à coefficients constants sur chacune des quatre périodes saisonnières (saison sèche fraîche, saison sèche chaude, premier lessivage, pleine saison des pluies), enchaînées sur un cycle annuel.
Il est résolu par la méthode de Runge–Kutta d'ordre 4 (RK4), dont la précision est contrôlée par comparaison avec la solution exacte, calculée par exponentielle de matrice.

> Les paramètres biologiques du modèle sont des valeurs synthétiques plausibles, et non des mesures de terrain.

## Structure du dépôt

```
.
├── data/
│   └── POWER_Point_Daily_20200101_20241231_012d39N_001d51W_LST.csv   données climatiques d'entrée
├── scripts/
│   ├── parametres_v2.py        paramètres saisonniers et simulation de contrôle
│   └── figures_chapitre3.py    figures, tableaux et chiffres du chapitre 3
├── requirements.txt
├── LICENSE
└── README.md
```

Les dossiers `figures/` et `tableaux/` sont créés à l'exécution.

## Reproduire les résultats

Les scripts ont été exécutés avec Python 3.10. Depuis la racine du dépôt :

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt

python scripts/parametres_v2.py
python scripts/figures_chapitre3.py
```

Chaque script accepte en argument facultatif le chemin d'un autre fichier CSV NASA POWER ; par défaut, il lit celui du dossier `data/`.

### `scripts/parametres_v2.py`

Affiche les moyennes climatiques saisonnières (**tableau 3.1**), la date de début du premier lessivage pour chaque année, les paramètres de chaque saison, les moyennes mensuelles simulées et leur comparaison aux observations. Il produit aussi :

| Fichier | Contenu |
|---|---|
| `figures/controle_parametres_v2.png` | Figure de contrôle du cycle annuel de $O$ (non reprise dans le mémoire) |
| `tableaux/parametres_v2.csv` | Paramètres par saison |

### `scripts/figures_chapitre3.py`

Durée d'exécution : environ 30 secondes.

| Fichier | Mémoire |
|---|---|
| `figures/fig3_convergence.pdf` | Figure 3.2 : erreur de RK4 en fonction du pas de temps |
| `figures/fig3_reference.pdf` | Figure 3.3 : scénario de référence |
| `figures/fig3_cycle_O.pdf` | Figure 3.4 : oxygène dissous sur un cycle annuel |
| `figures/fig3_cycle_LA.pdf` | Figure 3.5 : $L$ et $A$ sur un cycle annuel |
| `figures/fig3_mu_m.pdf` | Figure 3.6 : rôle de $\mu - m$ |
| `figures/fig3_sensibilite_k2_T.pdf` | Figure 3.7 : sensibilité à $k_2$ et à la température |
| `figures/fig3_impulsion.pdf` | Figure 3.8 : intensité de l'impulsion du premier lessivage |
| `tableaux/tab3_saisons.tex` | Tableau 3.3 : paramètres des scénarios saisonniers |
| `tableaux/tab3_convergence.tex` | Tableau 3.4 : erreur maximale de RK4 |
| `tableaux/tab3_minima.tex` | Tableau 3.5 : valeurs minimales sur un cycle annuel |
| `tableaux/tab3_sensibilite.tex` | Tableau 3.8 : analyse de sensibilité |
| `tableaux/resultats_ch3.txt` | Chiffres cités dans le texte, dont les moyennes mensuelles (tableau 3.6) et la confrontation aux observations (tableau 3.7) |

Les fichiers `tab3_*.tex` contiennent le corps des tableaux ; dans le mémoire, ils ont reçu ensuite une mise en forme typographique (en-têtes en gras, libellés).

Les figures du mémoire ont été produites avec Matplotlib 3.11 et la police Inter. Avec les versions de `requirements.txt` et la police par défaut de Matplotlib (DejaVu Sans), les courbes et les valeurs sont identiques ; seule la typographie des textes diffère.

## Source des données

Données journalières NASA POWER, réanalyse MERRA-2, du 1er janvier 2020 au 31 décembre 2024, au point 12,39° N ; 1,51° O (Ouagadougou) : vitesse du vent à 10 m (`WS10M`), température de l'air à 2 m (`T2M`) et précipitations corrigées (`PRECTOTCORR`).

NASA Langley Research Center, *POWER Data Access Viewer : données journalières MERRA-2 (vent à 10 m, température à 2 m, précipitations corrigées), point 12,39 N – 1,51 O, 2020–2024*, 2026. <https://power.larc.nasa.gov/data-access-viewer/> (consulté le 30 novembre 2026).

Ces données sont publiques.

## Licence

Code distribué sous licence MIT (voir [LICENSE](LICENSE)).
