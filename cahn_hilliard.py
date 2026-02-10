"""
Module pour la simulation de l'équation de Cahn-Hilliard.
Contient toutes les fonctions nécessaires pour la simulation numérique.
"""

import numpy as np
from scipy.fft import dctn, idctn


class CahnHilliardSolver:
    """
    Solveur pour l'équation de Cahn-Hilliard avec schéma semi-implicite spectral.
    """
    
    def __init__(self, Nx, Ny, Lx, Ly, gamma, M):
        """
        Initialise le solveur.
        
        Paramètres:
        -----------
        Nx, Ny : int
            Nombre de points de grille
        Lx, Ly : float
            Taille du domaine
        gamma : float
            Coefficient de tension interfaciale
        M : float
            Mobilité
        """
        self.Nx = Nx
        self.Ny = Ny
        self.Lx = Lx
        self.Ly = Ly
        self.h = Lx / Nx
        self.gamma = gamma
        self.M = M
        
        # Précalcul des valeurs propres du laplacien
        self.mu_k = self._precomputer_eigenvalues()
    
    def _precomputer_eigenvalues(self):
        """Précalcule les valeurs propres de -Δ_h en base DCT (Neumann)."""
        kx = np.arange(self.Nx)
        ky = np.arange(self.Ny)
        KX, KY = np.meshgrid(kx, ky)
        mu_k = (2.0 / self.h**2) * (1.0 - np.cos(np.pi * KX / self.Nx)) + \
               (2.0 / self.h**2) * (1.0 - np.cos(np.pi * KY / self.Ny))
        return mu_k
    
    def initialiser_concentration(self, c_mean=0.0, epsilon=0.05, seed=None):
        """
        Initialise le champ de concentration avec un bruit gaussien.
        
        Paramètres:
        -----------
        c_mean : float
            Concentration moyenne
        epsilon : float
            Amplitude du bruit
        seed : int, optional
            Graine pour la reproductibilité
        
        Retour:
        -------
        c : ndarray (Ny, Nx)
            Champ de concentration initial
        """
        if seed is not None:
            np.random.seed(seed)
        
        bruit = np.random.randn(self.Ny, self.Nx)
        c = c_mean + epsilon * bruit
        c = np.clip(c, -1.0, 1.0)
        
        return c
    
    def laplacien(self, u):
        """
        Calcule le laplacien discret avec conditions de Neumann homogènes (ordre 2).
        
        Paramètres:
        -----------
        u : ndarray (Ny, Nx)
            Champ dont on veut calculer le laplacien
        
        Retour:
        -------
        lap_u : ndarray (Ny, Nx)
            Laplacien de u
        """
        Ny, Nx = u.shape
        lap_u = np.zeros_like(u)
        h = self.h
        
        # Intérieur du domaine
        lap_u[1:-1, 1:-1] = (
            u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4*u[1:-1, 1:-1]
        ) / h**2
        
        # Bords avec conditions de Neumann
        lap_u[0, 1:-1] = (u[1, 1:-1] + u[1, 1:-1] + u[0, 2:] + u[0, :-2] - 4*u[0, 1:-1]) / h**2
        lap_u[-1, 1:-1] = (u[-2, 1:-1] + u[-2, 1:-1] + u[-1, 2:] + u[-1, :-2] - 4*u[-1, 1:-1]) / h**2
        lap_u[1:-1, 0] = (u[2:, 0] + u[:-2, 0] + u[1:-1, 1] + u[1:-1, 1] - 4*u[1:-1, 0]) / h**2
        lap_u[1:-1, -1] = (u[2:, -1] + u[:-2, -1] + u[1:-1, -2] + u[1:-1, -2] - 4*u[1:-1, -1]) / h**2
        
        # Coins
        lap_u[0, 0] = (u[1, 0] + u[1, 0] + u[0, 1] + u[0, 1] - 4*u[0, 0]) / h**2
        lap_u[0, -1] = (u[1, -1] + u[1, -1] + u[0, -2] + u[0, -2] - 4*u[0, -1]) / h**2
        lap_u[-1, 0] = (u[-2, 0] + u[-2, 0] + u[-1, 1] + u[-1, 1] - 4*u[-1, 0]) / h**2
        lap_u[-1, -1] = (u[-2, -1] + u[-2, -1] + u[-1, -2] + u[-1, -2] - 4*u[-1, -1]) / h**2
        
        return lap_u
    
    def calculer_gradient_energie(self, c):
        """Calcule |∇c|² pour l'énergie libre."""
        dc_dx = np.zeros_like(c)
        dc_dy = np.zeros_like(c)
        h = self.h
        
        # Différences finies centrées pour l'intérieur
        dc_dx[:, 1:-1] = (c[:, 2:] - c[:, :-2]) / (2 * h)
        dc_dy[1:-1, :] = (c[2:, :] - c[:-2, :]) / (2 * h)
        
        # Bords — différences décentrées
        dc_dx[:, 0] = (c[:, 1] - c[:, 0]) / h
        dc_dx[:, -1] = (c[:, -1] - c[:, -2]) / h
        dc_dy[0, :] = (c[1, :] - c[0, :]) / h
        dc_dy[-1, :] = (c[-1, :] - c[-2, :]) / h
        
        return dc_dx**2 + dc_dy**2
    
    def masse_totale(self, c):
        """Calcule la masse totale (intégrale de c)."""
        return self.h**2 * np.sum(c)
    
    def energie_libre(self, c):
        """Calcule l'énergie libre totale."""
        psi = 0.25 * (c**2 - 1)**2
        grad_squared = self.calculer_gradient_energie(c)
        return self.h**2 * np.sum(psi + 0.5 * self.gamma * grad_squared)
    
    def pas_temps_semi_implicite(self, c, dt, S=2.0):
        """
        Effectue un pas de temps avec le schéma semi-implicite spectral (DCT).
        
        Paramètres:
        -----------
        c : ndarray (Ny, Nx)
            Champ de concentration au temps n
        dt : float
            Pas de temps
        S : float
            Constante de stabilisation
        
        Retour:
        -------
        c_new : ndarray (Ny, Nx)
            Champ de concentration au temps n+1
        """
        f_prime = c**3 - c
        
        c_hat = dctn(c, type=2, norm='ortho')
        f_hat = dctn(f_prime, type=2, norm='ortho')
        
        numerateur = (1.0 + dt * self.M * S * self.mu_k) * c_hat - dt * self.M * self.mu_k * f_hat
        denominateur = 1.0 + dt * self.M * self.mu_k * (S + self.gamma * self.mu_k)
        c_hat_new = numerateur / denominateur
        
        c_new = idctn(c_hat_new, type=2, norm='ortho')
        
        return c_new
    
    def simuler(self, c_initial, dt, T_final, save_interval=1):
        """
        Lance une simulation complète.
        
        Paramètres:
        -----------
        c_initial : ndarray
            Condition initiale
        dt : float
            Pas de temps
        T_final : float
            Temps final
        save_interval : int
            Intervalle de sauvegarde
        
        Retour:
        -------
        resultats : dict
            Contient snapshots, temps, masses, énergies
        """
        import time
        
        n_steps = int(T_final / dt)
        c = c_initial.copy()
        
        snapshots = [c.copy()]
        snapshot_times = [0.0]
        masses = [self.masse_totale(c)]
        energies = [self.energie_libre(c)]
        
        start_time = time.time()
        
        for n in range(1, n_steps + 1):
            c = self.pas_temps_semi_implicite(c, dt)
            t = n * dt
            
            if n % save_interval == 0:
                snapshots.append(c.copy())
                snapshot_times.append(t)
                masses.append(self.masse_totale(c))
                energies.append(self.energie_libre(c))
        
        elapsed = time.time() - start_time
        
        return {
            'snapshots': snapshots,
            'times': snapshot_times,
            'masses': masses,
            'energies': energies,
            'c_final': c,
            'elapsed': elapsed
        }
