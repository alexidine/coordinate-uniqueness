from typing import Dict, List, Tuple, Iterable

import numpy as np

class Molecule:
   
    def __init__(self, n_atoms: int, atoms: List[str]):
        self.n_atoms: int = n_atoms
        self.atoms: List[str] = atoms
        self.bonds: np.ndarray = np.zeros(n_atoms - 1, dtype=float)
        self.angles: np.ndarray = np.zeros(n_atoms - 2, dtype=float)
        self.atom_dist_mat: np.ndarray

    def add_internal_coords(self, coords: List[float]):
        bond_idx = 0; angle_idx = 0
        pass

    def internal_coords_to_xyz():
        pass
    
    def xyz_to_distance():
        pass