"""
Molecule parsing and internal‑coordinate utilities.
"""

from __future__ import annotations
import re
import math
from typing import List, Tuple, Optional, Dict, Any

import numpy as np


# ----------------------------------------------------------------------
# Helper parsing utilities
# ----------------------------------------------------------------------
def _clean_line(line: str) -> str:
    """Strip trailing comments (marked with *) and whitespace."""
    line = re.sub(r"\*.*", "", line)      # remove Fortran‑style comment
    return line.strip()


def _parse_theory(lines: List[str]) -> Tuple[str, int]:
    """Return the first non‑blank line (theory) and the index after it."""
    for i, raw in enumerate(lines):
        line = _clean_line(raw)
        if line:
            return line, i + 1
    return "unknown", 0




def _parse_zmatrix(lines: List[str], start: int) -> Tuple[
    List[List[Optional[object]]], int, Dict[str, float]
]:
    """
    Parse the Z‑matrix block.
    Returns:
        rows   – list of [atom, bond_ref, bond_var, angle_ref, angle_var, dihed_ref, dihed_var]
                 where the *_var entries are either a string (variable name) or a float.
        next_i – index of the first line after the Z‑matrix block.
        var_dict – mapping of variable names → numeric values (filled later).
    """
    zmat: List[List[Optional[object]]] = []
    i = start
    while i < len(lines):
        raw = lines[i]
        line = _clean_line(raw)
        if not line:          # blank line ends the Z‑matrix
            break
        tokens = line.split()
        atom = tokens[0]
        # start with all fields as None
        row: List[Optional[object]] = [atom, None, None, None, None, None, None]
        if len(tokens) >= 3:
            row[1] = int(tokens[1]) - 1          # bond reference (0‑based)
            row[2] = tokens[2]                   # bond variable (string or number)
        if len(tokens) >= 5:
            row[3] = int(tokens[3]) - 1          # angle reference
            row[4] = tokens[4]                   # angle variable
        if len(tokens) >= 7:
            row[5] = int(tokens[5]) - 1          # dihedral reference
            row[6] = tokens[6]                   # dihedral variable
        zmat.append(row)
        i += 1
    return zmat, i, {}   # var_dict will be filled in the next step


def _parse_variable_definitions(lines: List[str], start: int) -> Tuple[Dict[str, float], int]:
    """
    Parse lines of the form  VAR  =  value   (value may be in scientific notation).
    Stops when a line does not contain an '='.
    Returns the dictionary and the index of the first non‑variable line.
    """
    var_dict: Dict[str, float] = {}
    i = start
    while i < len(lines):
        raw = lines[i]
        line = _clean_line(raw)
        if not line or "=" not in line:
            break
        # split on '=', keep left and right parts
        left, right = line.split("=", 1)
        var = left.strip()
        # right part may have trailing comments; keep only the first token
        val_str = right.split()[0]
        try:
            var_dict[var] = float(val_str)
        except ValueError:
            raise ValueError(f"Could not parse numeric value for variable '{var}': '{val_str}'")
        i += 1
    return var_dict, i


def _parse_distance_matrix(lines: List[str], start: int) -> Tuple[List[List[float]], int]:
    """Parse the inter‑atomic distance matrix (expects a header line with the phrase)."""
    # Find header
    i = start
    while i < len(lines) and "Interatomic distance matrix" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise ValueError("Could not locate 'Interatomic distance matrix' in the file.")
    i += 1                     # skip the header line itself

    # Next line contains column labels like [1] [2] …
    label_line = lines[i]
    label_matches = re.findall(r'\[\s*(\d+)\s*\]', label_line)
    n_atoms = len(label_matches)
    i += 1                     # first data row

    # Initialise matrix
    dist: List[List[float]] = [[0.0] * n_atoms for _ in range(n_atoms)]

    for row_idx in range(n_atoms):
        if i >= len(lines):
            break
        raw = lines[i]
        line = _clean_line(raw)
        if not line:
            i += 1
            continue
        parts = line.split()
        # first token is the row label (e.g. "H    [ 1]"); remaining are distances
        nums = [float(x) for x in parts[1:]]
        # Pad/truncate to expected length
        if len(nums) < n_atoms:
            nums += [0.0] * (n_atoms - len(nums))
        elif len(nums) > n_atoms:
            nums = nums[:n_atoms]
        for col_idx, value in enumerate(nums):
            dist[row_idx][col_idx] = value
            dist[col_idx][row_idx] = value   # enforce symmetry
        i += 1
    return dist, i


def _canonical_id(atom_symbols: List[str], dist_mat: List[List[float]]) -> str:
    """
    Build a permutation‑invariant identifier.
    For each atom we store (symbol, sorted tuple of distances to all other atoms);
    sorting the list of these tuples yields a canonical ordering.
    """
    n = len(atom_symbols)
    rows: List[Tuple[str, Tuple[float, ...]]] = []
    for idx, sym in enumerate(atom_symbols):
        drow = tuple(dist_mat[idx][j] for j in range(n))
        rows.append((sym, drow))
    rows.sort()  # lexicographic on (symbol, distance tuple)

    parts = []
    for sym, drow in rows:
        parts.append(sym + "_" + "_".join(f"{d:.6f}" for d in drow))
    return "|".join(parts)

def _strip_star(name: Optional[str]) -> Optional[str]:
    """Remove trailing/leading asterisks used in the Z‑matrix."""
    if isinstance(name, str):
        return name.strip('*')
    return name

# ----------------------------------------------------------------------
# Main parsing function
# ----------------------------------------------------------------------
def parse_zmat(text: str) -> Tuple[
    str,                                 # canonical identifier
    List[List[Optional[object]]],       # Z‑matrix with *numeric* values
    List[List[float]],                  # distance matrix
    str                                  # level of theory
]:
    """
    Parse a Z‑matrix / distance‑matrix file.

    Returns
    -------
    mol_id : str
        Permutation‑invariant identifier (canonical string).
    zmatrix : List[List[Optional[object]]]
        Each inner list has the form
        [atom_symbol,
         bond_ref (int or None), bond_val (float or None),
         angle_ref (int or None), angle_val (float or None),
         dihed_ref (int or None), dihed_val (float or None)].
        Missing entries are None.
    distance_matrix : List[List[float]]
        Symmetric matrix of inter‑atomic distances (Å).
    theory : str
        Level of theory taken from the first non‑blank line.
    """
    lines = text.splitlines()

    # 1. Theory line
    theory, idx = _parse_theory(lines)

    # 2. Z‑matrix (still may contain variable names)
    zmat_raw, idx, _ = _parse_zmatrix(lines, idx)

    # 3. Variable definitions (the lines like "RNH  =   1.068634284571351")
    var_dict, idx = _parse_variable_definitions(lines, idx)

    # 4. Distance matrix
    distance_matrix, idx = _parse_distance_matrix(lines, idx)

    # 5. Substitute variable names with their numeric values
    zmat: List[List[Optional[object]]] = []
    for row in zmat_raw:
        new_row = [row[0]]                     # atom symbol
        # bond
        if row[1] is None:
            new_row.extend([None, None])
        else:
            bond_ref = row[1]
            bond_var = row[2]
            if isinstance(bond_var, str):
                if bond_var not in var_dict:
                    raise ValueError(f"Undefined bond variable '{bond_var}'")
                bond_val = var_dict[bond_var]
            else:
                bond_val = float(bond_var)     # already a number
            new_row.extend([bond_ref, bond_val])

        # angle
        if row[3] is None:
            new_row.extend([None, None])
        else:
            angle_ref = row[3]
            angle_var = row[4]
            if isinstance(angle_var, str):
                if angle_var not in var_dict:
                    raise ValueError(f"Undefined angle variable '{angle_var}'")
                angle_val = var_dict[angle_var]
            else:
                angle_val = float(angle_var)
            new_row.extend([angle_ref, angle_val])

        # dihedral
        if row[5] is None:
            new_row.extend([None, None])
        else:
            dihed_ref = row[5]
            dihed_var = row[6]
            if isinstance(dihed_var, str):
                if dihed_var not in var_dict:
                    raise ValueError(f"Undefined dihedral variable '{dihed_var}'")
                dihed_val = var_dict[dihed_var]
            else:
                dihed_val = float(dihed_var)
            new_row.extend([dihed_ref, dihed_val])

        zmat.append(new_row)

    # 6. Atom symbols (taken from the Z‑matrix column 0)
    atom_symbols = [row[0] for row in zmat]

    # 7. Canonical identifier
    mol_id = _canonical_id(atom_symbols, distance_matrix)

    return mol_id, zmat, distance_matrix, theory


# ----------------------------------------------------------------------
# Simple data holder
# ----------------------------------------------------------------------
class Molecule:
    """
    Container for a parsed molecule.

    Attributes
    ----------
    mol_id : str
        Permutation‑invariant identifier.
    zmatrix : List[List[Optional[object]]]
        Numeric Z‑matrix (see :func:`parse_zmat`).
    distance_matrix : List[List[float]]
        Symmetric matrix of inter‑atomic distances (Å).
    theory : str
        Level of theory string from the file.
    """
    def __init__(
        self,
        mol_id: str,
        zmatrix: Optional[List[List[Optional[object]]]] = None,
        distance_matrix: Optional[List[List[float]]] = None,
        theory: Optional[str] = None,
    ) -> None:
        self.mol_id = mol_id
        self.zmatrix = zmatrix if zmatrix is not None else []
        self.distance_matrix = (
            distance_matrix if distance_matrix is not None else []
        )
        self.theory = theory if theory is not None else "unknown"

    def __repr__(self) -> str:
        return (
            f"Molecule(id={self.mol_id!r}, "
            f"natoms={len(self.zmatrix)}, "
            f"theory={self.theory!r})"
        )


# ----------------------------------------------------------------------
# Z‑matrix → Cartesian coordinates (requires numeric values)
# ----------------------------------------------------------------------
def zmatrix_to_cartesian(zmat: List[List[Optional[object]]]) -> np.ndarray:
    """
    Convert a Z‑matrix that already contains *numeric* bond, angle and dihedral
    values to Cartesian coordinates (Å).

    Returns
    -------
    coords : np.ndarray of shape (natoms, 3)
        Cartesian coordinates for each atom in the same order as the Z‑matrix.

    The algorithm follows the standard Z‑matrix placement:
        * Atom 0 at the origin.
        * Atom 1 on the +x axis at distance b01.
        * Atom 2 in the xy‑plane using b12 and angle θ012.
        * For i ≥ 3: place using bond to ref_b, angle to ref_a‑ref_b‑i,
          dihedral to ref_c‑ref_a‑ref_b‑i.
    """
    if not zmat:
        return np.zeros((0, 3))

    natoms = len(zmat)
    coords = np.zeros((natoms, 3), dtype=float)

    # Helper to safely extract a numeric float; raises if missing where required.
    def _get_float(row: List[Optional[object]], pos: int) -> float:
        val = row[pos]
        if val is None:
            raise ValueError(f"Expected a numeric value at position {pos} in Z‑matrix row {row}")
        return float(val)

    # Atom 0 stays at (0,0,0)

    if natoms >= 2:
        b01 = _get_float(zmat[1], 2)          # bond length to atom 0
        coords[1] = [b01, 0.0, 0.0]           # on +x axis

    if natoms >= 3:
        b12 = _get_float(zmat[2], 2)          # bond to atom 1
        theta = _get_float(zmat[2], 4)        # angle atom0‑atom1‑atom2 (radians)
        # place in xy‑plane
        coords[2, 0] = b12 * math.cos(theta)
        coords[2, 1] = b12 * math.sin(theta)
        # z stays 0

    # Atoms 3 …
    for i in range(3, natoms):
        row = zmat[i]
        b_ij = _get_float(row, 2)             # bond length to ref_b
        theta = _get_float(row, 4)            # angle ref_a‑ref_b‑atom_i (rad)
        phi = _get_float(row, 6)              # dihedral ref_c‑ref_a‑ref_b‑atom_i (rad)

        ib = int(row[1])      # bond reference index
        ia = int(row[3])      # angle reference index
        ic = int(row[5])      # dihedral reference index

        # Vector a→b
        ab = coords[ib] - coords[ia]
        norm_ab = np.linalg.norm(ab)
        if norm_ab == 0:
            raise ValueError(f"Zero bond length between atoms {ia} and {ib}.")
        e_b = ab / norm_ab                         # unit vector along existing bond

        # Vector b→c (needed for the plane)
        bc = coords[ic] - coords[ib]
        # Normal to the plane a‑b‑c: n = (b‑a) × (c‑b)
        n = np.cross(ab, bc)
        norm_n = np.linalg.norm(n)
        if norm_n == 0:
            raise ValueError(f"Reference atoms {ia},{ib},{ic} are collinear.")
        e_n = n / norm_n                           # unit normal to the plane

        # Build orthonormal basis:
        #   x_axis = e_b
        #   y_axis = e_n × e_b
        #   z_axis = e_n
        y_axis = np.cross(e_n, e_b)
        norm_y = np.linalg.norm(y_axis)
        if norm_y == 0:
            raise ValueError("Degenerated frame while building axes.")
        e_y = y_axis / norm_y
        e_z = e_n

        # Local coordinates of the new atom in the (x,y,z) frame:
        #   x_loc = -b_ij * cos(theta)
        #   y_loc =  b_ij * sin(theta) * cos(phi)
        #   z_loc =  b_ij * sin(theta) * sin(phi)
        x_loc = -b_ij * math.cos(theta)
        y_loc = b_ij * math.sin(theta) * math.cos(phi)
        z_loc = b_ij * math.sin(theta) * math.sin(phi)

        # Transform back to global coordinates:
        vec = (
            x_loc * e_b +
            y_loc * e_y +
            z_loc * e_z
        )
        coords[i] = coords[ib] + vec

    return coords


# ----------------------------------------------------------------------
# Redundant internal coordinates from a numeric Z‑matrix
# ----------------------------------------------------------------------
def redundant_internal_coordinates(
    zmat: List[List[Optional[object]]],
    dist_mat: List[List[float]],
) -> Dict[str, List[float]]:
    """
    Given a *numeric* Z‑matrix and the distance matrix, compute the
    redundant set of internal coordinates:
        * all bond lengths (i,j)
        * all bond angles (i,j,k) where j is bonded to both i and k
        * all dihedral angles (i,j,k,l) where the central bond (j,k) exists.

    Returns a dictionary with keys ``"bonds"``, ``"angles"``, ``"dihedrals"``,
    each containing a list of values (bond lengths in Å, angles and dihedrals
    in **radians**).

    Connectivity is inferred from the distance matrix using a simple covalent
    cutoff of 2.0 Å (adjust if you need a different threshold).
    """
    # ------------------------------------------------------------------
    # 1. Convert Z‑matrix → Cartesian coordinates (requires numeric values)
    # ------------------------------------------------------------------
    try:
        cart = zmatrix_to_cartesian(zmat)
    except ValueError as exc:
        raise ValueError(
            "The Z‑matrix must contain numeric bond/angle/dihedral values."
        ) from exc

    natoms = len(cart)

    # ------------------------------------------------------------------
    # 2. Determine connectivity from the distance matrix
    # ------------------------------------------------------------------
    COVALENT_CUTOFF = 2.0   # Å – tweak for your chemistry if needed
    bonded: List[set[int]] = [set() for _ in range(natoms)]
    for i in range(natoms):
        for j in range(i + 1, natoms):
            if dist_mat[i][j] <= COVALENT_CUTOFF:
                bonded[i].add(j)
                bonded[j].add(i)

    # ------------------------------------------------------------------
    # 3. Helper geometry functions (using NumPy for clarity)
    # ------------------------------------------------------------------
    def vec_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a - b

    def norm(v: np.ndarray) -> float:
        return float(np.linalg.norm(v))

    # ------------------------------------------------------------------
    # 4. Collect bonds, angles, dihedrals
    # ------------------------------------------------------------------
    bonds: List[float] = []
    angles: List[float] = []
    dihedrals: List[float] = []

    # Bonds (i < j)
    for i in range(natoms):
        for j in bonded[i]:
            if i < j:
                bonds.append(norm(vec_sub(cart[i], cart[j])))

    # Angles (i‑j‑k) where j is the vertex and both i,k bonded to j
    for j in range(natoms):
        nbrs = list(bonded[j])
        for idx1 in range(len(nbrs)):
            for idx2 in range(idx1 + 1, len(nbrs)):
                i = nbrs[idx1]
                k = nbrs[idx2]
                v1 = vec_sub(cart[i], cart[j])
                v2 = vec_sub(cart[k], cart[j])
                cosang = np.dot(v1, v2) / (norm(v1) * norm(v2))
                cosang = max(-1.0, min(1.0, cosang))   # clamp
                angles.append(math.acos(cosang))

    # Dihedrals (i‑j‑k‑l) where the central bond j‑k exists
    for j in range(natoms):
        for k in bonded[j]:
            if j >= k:          # process each central bond once
                continue
            for i in bonded[j]:
                if i == k:
                    continue
                for l in bonded[k]:
                    if l == j:
                        continue
                    # avoid duplicate dihedrals (i,l ordering)
                    if i > l:
                        continue
                    # vectors
                    b1 = vec_sub(cart[j], cart[i])   # i → j
                    b2 = vec_sub(cart[k], cart[j])   # j → k
                    b3 = vec_sub(cart[l], cart[k])   # k → l

                    # normalize b2
                    b2_norm = norm(b2)
                    if b2_norm == 0:
                        continue
                    b2_unit = b2 / b2_norm

                    # projections onto plane perpendicular to b2
                    v1 = b1 - np.dot(b1, b2_unit) * b2_unit
                    w1 = b3 - np.dot(b3, b2_unit) * b2_unit

                    # angle between v1 and w1
                    dot_vw = np.dot(v1, w1)
                    norm_v1 = norm(v1)
                    norm_w1 = norm(w1)
                    if norm_v1 == 0 or norm_w1 == 0:
                        continue
                    cos_phi = dot_vw / (norm_v1 * norm_w1)
                    cos_phi = max(-1.0, min(1.0, cos_phi))
                    phi = math.acos(cos_phi)

                    # sign using triple product (b2 × v1)·w1
                    cross = np.cross(b2_unit, v1)
                    if np.dot(cross, w1) < 0:
                        phi = -phi
                    dihedrals.append(phi)

    return {"bonds": bonds, "angles": angles, "dihedrals": dihedrals}


# ----------------------------------------------------------------------
# Example usage (uncomment to test)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    sample = """
frozen-core CCSD / cc-pVDZ
H
N 1 RNH*
O 2 RNO* 1 AHNO*

All units below are in Angstroms for distances and degrees for angles.

frozen-core CCSD / cc-pVDZ 
RNH  =        1.068634284571351 
RNO  =        1.210626131709865 
AHNO =      107.854253386324515 

   Interatomic distance matrix (Angstroms)

                 H             N             O
                [ 1]        [ 2]        [ 3]
  H    [ 1]     0.00000
  N    [ 2]     1.06864     0.00000
  O    [ 3]     1.84415     1.21063     0.00000
"""
    mol_id, zmat, dist, theory = parse_zmat(sample)
    print("mol_id:", mol_id)
    print("theory:", theory)
    print("zmat:", zmat)
    print("dist:", dist)
