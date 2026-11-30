import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Iterable

class MolecularGraph:
    """
    Attributes
    ----------
    n_atoms : int
        Number of atoms in the molecule.
    elements : list[str]
        Atomic symbols (e.g. 'C', 'H', 'O').
    xyz : np.ndarray, shape (n_atoms, 3)
        Cartesian coordinates (Å or any length unit you prefer).
    bonds : list[dict[int, float]]
        For each atom i, bonds[i] maps neighbor j -> bond length (float).
        The graph is undirected; we store the entry in both directions.
    """

    def __init__(self, n_atoms: int):
        self.n_atoms: int = n_atoms
        self.elements: List[str] = [None] * n_atoms
        self.xyz: np.ndarray = np.zeros((n_atoms, 3), dtype=float)
        self.bonds: List[Dict[int, float]] = [defaultdict(float) for _ in range(n_atoms)]

        self._dist_mat: np.ndarray | None = None
        self._angle_list: List[Tuple[int, int, int, float]] | None = None

    # ---------------------------- #
    # atom / bond manipulation
    # ---------------------------- #
    def set_atom(self, idx: int, symbol: str, coord: Iterable[float]) -> None:
        self.elements[idx] = symbol
        self.xyz[idx] = np.asarray(coord, dtype=float)

    def add_bond(self, i: int, j: int, length: float) -> None:
        if not (0 <= i < self.n_atoms and 0 <= j < self.n_atoms):
            raise IndexError("Atom index out of range.")
        self.bonds[i][j] = length
        self.bonds[j][i] = length

    # ---------------------------- #
    # queries
    # ---------------------------- #
    def neighbors(self, i: int) -> Iterable[Tuple[int, float]]:
        return self.bonds[i].items()

    def bond_length(self, i: int, j: int) -> float:
        return self.bonds[i].get(j, 0.0)

    def has_bond(self, i: int, j: int) -> bool:
        return j in self.bonds[i]


    def all_pairwise_distances(self) -> np.ndarray:
        # result is cached after first call
        if self._dist_mat is None:
            diff = self.xyz[:, np.newaxis, :] - self.xyz[np.newaxis, :, :]
            self._dist_mat = np.sqrt(np.sum(diff**2, axis=-1))
        return self._dist_mat

    def distance(self, i: int, j: int) -> float:
        return self.all_pairwise_distances()[i, j]


    def _compute_angles(self) -> List[Tuple[int, int, int, float]]:
        angles: List[Tuple[int, int, int, float]] = []
        for j in range(self.n_atoms):
            nbrs = list(self.bonds[j].keys())
            n = len(nbrs)
            if n < 2:
                continue
            for a in range(n):
                i = nbrs[a]
                vec_ij = self.xyz[i] - self.xyz[j]
                norm_ij = np.linalg.norm(vec_ij)
                if norm_ij == 0:
                    continue
                for b in range(a + 1, n):
                    k = nbrs[b]
                    vec_kj = self.xyz[k] - self.xyz[j]
                    norm_kj = np.linalg.norm(vec_kj)
                    if norm_kj == 0:
                        continue
                    cos_theta = np.dot(vec_ij, vec_kj) / (norm_ij * norm_kj)
                    cos_theta = max(-1.0, min(1.0, cos_theta)) # clamp
                    theta_rad = np.arccos(cos_theta)
                    theta_deg = np.degrees(theta_rad)
                    angles.append((i, j, k, theta_deg))
        return angles

    def all_bond_angles(self) -> List[Tuple[int, int, int, float]]:
        # result is cached after first call
        if self._angle_list is None:
            self._angle_list = self._compute_angles()
        return self._angle_list

        # Optional: dict‑style O(1) lookup if you prefer that
    def angle_dict(self) -> Dict[Tuple[int, int, int], float]:
        """
        Returns a dictionary mapping (i, j, k) → angle in degrees.
        Built from the cached angle list.
        """
        if not hasattr(self, "_angle_dict"):
            self._angle_dict = {(i, j, k): ang for (i, j, k, ang) in self.all_bond_angles()}
        return self._angle_dict

    def angle(self, i: int, j: int, k: int) -> float:
        """Retrieve the angle i‑j‑k (assumes i and k are bonded to j)."""
        return self.angle_dict()[(i, j, k)]


    def __repr__(self) -> str:
        lines = [f"MolecularGraph with {self.n_atoms} atoms"]
        for i, sym in enumerate(self.elements):
            lines.append(f"  {i:2d}: {sym:2s} at {self.xyz[i]}")
        lines.append("  Bonds (stored length):")
        for i in range(self.n_atoms):
            for j, leng in self.bonds[i].items():
                if i < j:
                    lines.append(f"    {i}-{j}: {leng:.3f}")
        lines.append(f"  Number of angles: {len(self.all_bond_angles())}")
        return "\n".join(lines)

# ---------------------------- #
# test
# ---------------------------- #
if __name__ == "__main__":
    mol = MolecularGraph(3)

    mol.set_atom(0, "O", [0.000, 0.000, 0.000])
    mol.set_atom(1, "H", [0.957, 0.000, 0.000])   # placeholder coordinates
    mol.set_atom(2, "H", [-0.239, 0.927, 0.000])

    mol.add_bond(0, 1, 0.96)
    mol.add_bond(0, 2, 0.96)

    # Print the structure
    print(mol)
    print("\n--- Pairwise distance matrix (Å) ---")
    print(mol.all_pairwise_distances())

    print("\n--- All bond angles (i, j, k, angle°) ---")
    for i, j, k, ang in mol.all_bond_angles():
        print(f"{i}-{j}-{k}: {ang:.2f}°")

    # Example of O‑H‑H angle lookup
    print(f"\nAngle H-O-H (1-0-2) = {mol.angle(1, 0, 2):.2f}°")
