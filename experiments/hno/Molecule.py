from typing import Dict, List, Tuple, Iterable

import numpy as np

class Molecule:
   
    def __init__(self, n_atoms: int, atoms: List[str], bonds: List[float] | None = None, angles: List[float] | None = None, ref_dist_mat: np.ndarray | None = None):
        self.n_atoms: int = n_atoms
        self.atoms: List[str] = atoms

        # internal coords
        self.bonds: np.ndarray = np.zeros(n_atoms - 1, dtype=float) if bonds is None else bonds
        self.angles: np.ndarray = np.zeros(n_atoms - 2, dtype=float) if angles is None else angles

        # distance matrix
        self.ref_dist_mat: np.ndarray = np.zeros((n_atoms, n_atoms), dtype=float) if ref_dist_mat is None else ref_dist_mat
        self.dist_mat: np.ndarray = np.zeros((n_atoms, n_atoms), dtype=float)

        if (bonds is not None) and (angles is not None):
            self.calc_dist_mat()

    def calc_dist_mat(self):

        for i, bond in enumerate(self.bonds):
            self.dist_mat[i][i+1] = bond
            self.dist_mat[i+1][i] = bond

        for i, angle in enumerate(self.angles):
            bond0 = self.bonds[i]
            bond1 = self.bonds[i+1]
            bond2 = self._cos_rule(bond0, bond1, angle)

            self.dist_mat[i][i+2] = bond2
            self.dist_mat[i+2][i] = bond2

        return self.dist_mat

    def _cos_rule(self, s1: float, s2: float, a: float, rad: bool = False) -> float:
        if not rad:
            a = np.deg2rad(a)
        s3 = np.sqrt(s1**2 + s2**2 - (2*s1*s2*np.cos(a)))
        return s3

    def __repr__(self):
        lines = [f'Molecule {"".join(self.atoms)} with {self.n_atoms} atoms']

        lines.append(f'\n# ---------- ATOMS ---------- #')
        for idx, atom in enumerate(self.atoms):
            lines.append(f'index: {idx}; atom: {atom}')

        lines.append(f'\n# ---------- BONDS ---------- #')
        for i, bond in enumerate(self.bonds):
            lines.append(f'atoms: [{self.atoms[i]},{self.atoms[i+1]}]; bond: {bond}')

        lines.append(f'\n# ---------- BONDS ---------- #')
        for i, angle in enumerate(self.angles):
            lines.append(f'atoms: [{self.atoms[i]},{self.atoms[i+1]},{self.atoms[i+2]}]; angle: {angle}')

        return '\n'.join(lines)
