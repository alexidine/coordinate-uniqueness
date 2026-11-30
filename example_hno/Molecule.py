from typing import Dict, List, Tuple, Iterable

import numpy as np

class Molecule:
   
    def __init__(self, n_atoms: int, atoms: List[str]):
        self.n_atoms: int = n_atoms
        self.atoms: List[str] = atoms

        # internal coords
        self.bonds: np.ndarray = np.zeros(n_atoms - 1, dtype=float)
        self.angles: np.ndarray = np.zeros(n_atoms - 2, dtype=float)

        # distance matrix
        self.ref_dist_mat: np.ndarray = np.zeros((n_atoms, n_atoms), dtype=float)
        self.dist_mat: np.ndarray = np.zeros((n_atoms, n_atoms), dtype=float)

    def _calculate_dist_mat(self):

        for i, bond in enumerate(self.bonds):
            self.dist_mat[i][i+1] = bond
            self.dist_mat[i+1][i] = bond

        for i, angle in enumerate(self.angles):
            bond0 = self.bonds[i]
            bond1 = self.bonds[i+1]
            bond2 = _cos_rule(bond0, bond1, angle)

            self.dist_mat[i][i+2] = bond2
            self.dist_mat[i+2][i] = bond2

        return self.dist_mat


def _cos_rule(side_1: float, side_2: float, angle: float) -> float:
    return np.sqrt(side_1**2 + side_2**2 - 2*side_1*side_2*np.cos(angle))

