from typing import Dict, List, Tuple, Iterable

import numpy as np

class Molecule:
   
    def __init__(self, 
                 n_atoms: int, 
                 atoms: List[str], 
                 bonds: List[float] | None = None, 
                 angles: List[float] | None = None, 
                 ref_dist_mat: np.ndarray | None = None):

        self.n_atoms: int = n_atoms
        self.atoms: List[str] = atoms

        # internal coords
        self.bonds: np.ndarray = np.zeros(n_atoms - 1, dtype=float) if bonds is None else bonds
        self.angles: np.ndarray = np.zeros(n_atoms - 2, dtype=float) if angles is None else angles

        self.z_mat = {
                'idx': [i for i in range(n_atoms)], 
                'type': atoms, 
                'bonds': bonds, 
                'angles': angles, 
                'dihe': []
        }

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


def zmatrix_to_cartesian(zmat):
    """
    Convert a Z-matrix to Cartesian coordinates.

    Parameters
    ----------
    zmat : list of dict
        Each dict corresponds to one atom (1-indexed in the description).
        Required keys:
          - 'idx'   : atom index (0‑based for Python convenience)
          - 'type'  : element symbol or atom label (optional, for output)
          - 'bond'  : (length, ref_idx)   # length to ref_idx
          - 'angle' : (angle, ref_idx1, ref_idx2)   # angle ref_idx1‑ref_idx2‑this
          - 'dihe'  : (dihedral, ref_idx1, ref_idx2, ref_idx3)   # torsion ref_idx1‑ref_idx2‑ref_idx3‑this
        For atom 1: only 'idx' and optionally 'type' are needed.
        For atom 2: 'bond' only.
        For atom 3: 'bond' and 'angle'.
        For atom >=4: all three.

    Returns
    -------
    cart : np.ndarray, shape (N,3)
        Cartesian coordinates in the same order as the input Z-matrix.
    symbols : list
        Element symbols (or labels) if provided, else None.
    """
    N = len(zmat)
    cart = np.zeros((N, 3))
    symbols = [z.get('type') for z in zmat]  # may contain None

    for i, entry in enumerate(zmat):
        idx = entry['idx']
        if i == 0:                     # Atom 1 at origin
            cart[idx] = [0.0, 0.0, 0.0]
            continue

        if i == 1:                     # Atom 2 on +x axis
            r, ref = entry['bond']
            cart[idx] = [r, 0.0, 0.0]
            continue

        if i == 2:                     # Atom 3 in xy‑plane
            r, ref1 = entry['bond']
            theta, ref2, ref3 = entry['angle']
            # ref2 is atom 1, ref3 is atom 2 (by convention)
            cart[idx] = [
                r * np.cos(theta),
                r * np.sin(theta),
                0.0
            ]
            continue

        # General case (i >= 3 -> atom index >=4 in 1‑based)
        r, ref_a = entry['bond']
        theta, ref_b, ref_c = entry['angle']
        phi, ref_d, ref_e, ref_f = entry['dihe']  # refs d-e-f correspond to a‑b‑c

        # Pull coordinates of the reference atoms
        ra = cart[ref_a]
        rb = cart[ref_b]
        rc = cart[ref_c]

        # Local orthonormal basis
        ez = rb - ra
        ez_norm = np.linalg.norm(ez)
        if ez_norm == 0:
            raise ValueError(f"Zero bond length between atoms {ref_a} and {ref_b}")
        ez = ez / ez_norm

        # Vector perpendicular to the a‑b bond in the plane of a‑b‑c
        v = rc - rb
        v_proj = np.dot(v, ez) * ez
        v_perp = v - v_proj
        v_perp_norm = np.linalg.norm(v_perp)
        if v_perp_norm < 1e-12:   # near‑linear a‑b‑c
            # Choose an arbitrary perpendicular direction
            # (e.g., rotate ez by 90° around any axis not parallel to ez)
            arbitrary = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ex = np.cross(ez, arbitrary)
            ex = ex / np.linalg.norm(ex)
        else:
            ex = v_perp / v_perp_norm

        ey = np.cross(ez, ex)   # already unit length because ez, ex are orthonormal

        # Local Cartesian coordinates of atom i
        xi = r * np.sin(theta) * np.cos(phi)
        yi = r * np.sin(theta) * np.sin(phi)
        zi = r * np.cos(theta)
        local = np.array([xi, yi, zi])

        # Transform back to global frame
        cart[idx] = ra + ex * xi + ey * yi + ez * zi

    return cart, symbols

