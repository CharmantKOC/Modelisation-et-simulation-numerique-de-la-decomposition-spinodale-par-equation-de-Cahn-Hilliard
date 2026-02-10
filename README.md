# Cahn-Hilliard Equation: Spinodal Decomposition Simulation

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.20+-orange.svg)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.3+-green.svg)](https://matplotlib.org/)

**Modélisation et simulation numérique de la décomposition spinodale par l'équation de Cahn-Hilliard**

![Cahn-Hilliard Animation](cahn_hilliard.gif)

## Description

Ce projet présente une implémentation numérique complète de l'équation de Cahn-Hilliard, une EDP non linéaire d'ordre quatre modélisant la **décomposition spinodale** dans les alliages binaires, polymères et fluides à deux phases.

### Caractéristiques principales

- **Schéma semi-implicite spectral** basé sur la transformée en cosinus discrète (DCT)
- **Stabilité inconditionnelle** : pas de temps 75× plus grands que les méthodes explicites
- **Conservation exacte de la masse** : erreur < 10⁻¹³
- **Complexité optimale** : O(N log N) grâce au schéma spectral
- **Simulations grande échelle** : 512×512 sur temps long (T = 10,000)

## Résultats

L'animation ci-dessus montre l'évolution complète de la décomposition spinodale avec 4 panneaux synchronisés :

- **Champ de concentration** : évolution spatiale de la séparation de phase
- **Conservation de masse** : vérification de la contrainte intégrale
- **Décroissance d'énergie** : validation du caractère dissipatif
- **Distribution statistique** : transition d'une gaussienne vers deux pics à ±1

## Physique du modèle

L'équation de Cahn-Hilliard décrit l'évolution de la concentration `c(x,t)` :

```
∂c/∂t = M∇²μ
μ = -γ∇²c + f'(c)
f(c) = (1/4)(1-c²)²
```

Où :

- `M` : mobilité moléculaire
- `γ` : paramètre d'énergie interfaciale (coefficient de gradient)
- `μ` : potentiel chimique
- `f(c)` : potentiel à double puits (favorise c ≈ ±1)

## Utilisation

### Installation

```bash
pip install numpy scipy matplotlib
```

### Simulation rapide

```python
from cahn_hilliard import CahnHilliardSolver

# Paramètres
solver = CahnHilliardSolver(
    Nx=256, Ny=256,           # Résolution spatiale
    Lx=64.0, Ly=64.0,         # Taille du domaine
    gamma=1.0, M=1.0,         # Paramètres physiques
    c_mean=0.0, epsilon=0.05  # Concentration moyenne et amplitude
)

# Condition initiale aléatoire
c0 = solver.initial_condition_random()

# Simulation
dt = 0.1
T_final = 5000.0
snapshots, times, masses, energies = solver.simulate(c0, dt, T_final, save_interval=50)
```

### Notebook interactif

Ouvrez `cahn_hilliard_simulation.ipynb` pour une démonstration complète avec :

- Visualisations interactives
- Analyses de conservation
- Génération d'animations GIF
- Études statistiques

## Méthode numérique

### Discrétisation semi-implicite

Le schéma traite les termes linéaires (diffusion) **implicitement** et les termes non linéaires **explicitement** :

```
(I + dt·M·γ·Δ²) c^(n+1) = c^n - dt·M·Δ(f'(c^n))
```

### Résolution spectrale (DCT)

La transformée en cosinus discrète (DCT) diagonalise le Laplacien avec **conditions de Neumann homogènes** :

```python
# Transformation spectrale
c_hat = dctn(c, norm='ortho')

# Résolution dans l'espace spectral
c_hat_new = (c_hat - dt*M*laplacian_hat*f_prime_hat) / (1 + dt*M*gamma*laplacian2_hat)

# Transformation inverse
c_new = idctn(c_hat_new, norm='ortho')
```

**Complexité** : O(N log N) par itération temporelle

## Validation

### Conservation de masse

```
∫ c(x,t) dx = ∫ c(x,0) dx = c_mean × Volume
```

Erreur relative : **< 10⁻¹³** sur toute la simulation

### Décroissance d'énergie

L'énergie libre de Cahn-Hilliard décroît monotonement :

```
F[c] = ∫ [(γ/2)|∇c|² + f(c)] dx
```

Réduction observée : **-91%** de l'énergie initiale

### Séparation de phase

État final : domaines purs avec **c ≈ ±1**, confirmant la stabilité thermodynamique

## Structure du projet

```
Modelisation_decomposition_spinodale/
│
├── cahn_hilliard.py              # Module Python principal
├── cahn_hilliard_simulation.ipynb  # Notebook Jupyter interactif
├── cahn_hilliard.gif             # Animation de démonstration
├── cahn_hilliard_modeling.pdf    # Documentation théorique complète
├── README.md                     # Ce fichier
└── .gitignore                    # Exclusions Git
```

## Documentation

Le fichier **`cahn_hilliard_modeling.pdf`** contient :

- Dérivation mathématique complète de l'équation
- Analyse numérique du schéma semi-implicite
- Démonstration de stabilité inconditionnelle
- Résultats numériques détaillés avec 512×512 sur T=10,000
- Mise en œuvre informatique Python

## Applications

- **Métallurgie** : séparation de phase dans les alliages binaires
- **Polymères** : démixtion de mélanges de polymères
- **Fluides** : séparation huile-eau et fluides binaires
- **Traitement d'images** : débruitage et segmentation
- **Biologie** : modélisation de membranes cellulaires

## Technologies

- **Python 3.8+**
- **NumPy** : calculs numériques vectorisés
- **SciPy** : transformées DCT (fftpack.dctn/idctn)
- **Matplotlib** : visualisations et animations
- **Jupyter** : environnement interactif

## Références

1. Cahn, J. W., & Hilliard, J. E. (1958). "Free Energy of a Nonuniform System. I. Interfacial Free Energy". *The Journal of Chemical Physics*, 28(2), 258-267.
2. Eyre, D. J. (1998). "Unconditionally Gradient Stable Time Marching the Cahn-Hilliard Equation". *Computational and Mathematical Models of Microstructural Evolution*, 529-546.
3. Cheng, M., & Warren, J. A. (2008). "An efficient algorithm for solving the phase field crystal model". *Journal of Computational Physics*, 227(12), 6241-6248.

## Auteur

**BALOGOUN Charmant**
 Contact : www.linkedin.com/in/charmant-balogoun-529b68244

 **N'hésitez pas à mettre une étoile si ce projet vous a été utile !**
