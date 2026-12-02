import re
import numpy as np

from Molecule import Molecule

def temp(path: str = 'structures/CCSD_T_PVTZ.txt') -> Molecule:
    with open(path, 'r') as f:
        struct = parse_geom(f.read())

    mol = Molecule(
            len(struct[0]), 
            struct[0], 
            struct[1], 
            struct[2], 
            struct[3]
    )

    return mol

def parse_zmat(text: str) -> dict:
    
    ''' sample input '''
    '''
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
    '''

    lines = [line.rstrip() for line in text.strip().splitlines()]

    atoms: List[str]     = []
    bonds: List[float]   = []
    angles: List[float]  = []
    diheds: List[float]  = []

    zmat_line = False

    for line in lines:
        l = line.split()

        if zmat_line == True:
            atoms.append(l[0])

    pass


    




def parse_geom(text):
    """
    Parse a geometry input in the specified format.

    Parameters
    ----------
    text : str
        The input text containing the geometry.

    Returns
    -------
    atoms : list[str]
        List of element symbols.
    bonds : list[float]
        Bond lengths (in the order they appear in the atom block, excluding the first atom).
    angles : list[float]
        Bond angles (in the order they appear in the atom block, excluding the first two atoms).
    atom_dist_matrix : np.ndarray
        Symmetric matrix of interatomic distances.
    """
    lines = [line.rstrip() for line in text.strip().splitlines()]

    # 1. Find the first line with '=' – start of variable definitions
    first_eq_idx = None
    for i, line in enumerate(lines):
        if '=' in line:
            first_eq_idx = i
            break
    if first_eq_idx is None:
        raise ValueError("No variable definitions found (no '=' in input)")

    # 2. Extract atom definition lines (before first_eq_idx)
    atom_lines = []
    for line in lines[:first_eq_idx]:
        stripped = line.strip()
        if stripped == "":
            continue
        parts = stripped.split()
        if not parts:
            continue
        # First token must be an element symbol (e.g., H, He, C, Cl, etc.)
        if not re.match(r'^[A-Z][a-z]?$', parts[0]):
            continue
        # If only one token, it's the first atom (no bond info)
        if len(parts) == 1:
            atom_lines.append(stripped)
            continue
        # If at least two tokens, second token should be an integer (bond to previous atom)
        if len(parts) >= 2 and re.match(r'^\d+$', parts[1]):
            atom_lines.append(stripped)
            continue
        # Otherwise not an atom line
    if not atom_lines:
        raise ValueError("No atom definition lines found before the first '='")
    atoms = [line.split()[0] for line in atom_lines]
    n = len(atoms)

    # 3. Parse variable definitions (from first_eq_idx until distance matrix header)
    var_dict = {}
    i = first_eq_idx
    while i < len(lines):
        line = lines[i].strip()
        if line == "":
            i += 1
            continue
        if line.startswith("Interatomic distance matrix"):
            break
        if '=' in line:
            m = re.match(r'([A-Za-z]+)\s*=\s*([0-9.]+(?:[eE][+-]?[0-9]+)?)', line)
            if m:
                var_name = m.group(1)
                val = float(m.group(2))
                var_dict[var_name] = val
        i += 1

    # 4. Extract bond and angle variable names from atom lines (excluding the first atom)
    bond_vars = []
    angle_vars = []
    for idx, line in enumerate(atom_lines[1:], start=1):  # idx = 1 .. n-1
        tokens = line.split()
        if len(tokens) >= 3:
            bond_var = tokens[2].rstrip('*')
            bond_vars.append(bond_var)
        if len(tokens) >= 5:
            angle_var = tokens[4].rstrip('*')
            angle_vars.append(angle_var)

    # 5. Map variable names to values
    bonds = [var_dict.get(v, float('nan')) for v in bond_vars]
    angles = [var_dict.get(v, float('nan')) for v in angle_vars]
    if any(np.isnan(b) for b in bonds):
        missing = [v for v, b in zip(bond_vars, bonds) if np.isnan(b)]
        raise ValueError(f"Missing values for bond variables: {missing}")
    if any(np.isnan(a) for a in angles):
        missing = [v for v, a in zip(angle_vars, angles) if np.isnan(a)]
        raise ValueError(f"Missing values for angle variables: {missing}")

    # 6. Parse the distance matrix
    dist_header_idx = None
    for i, line in enumerate(lines):
        if "Interatomic distance matrix" in line:
            dist_header_idx = i
            break
    if dist_header_idx is None:
        raise ValueError("Could not find distance matrix header")

    # Find column header line (element symbols)
    j = dist_header_idx + 1
    while j < len(lines) and lines[j].strip() == "":
        j += 1
    if j >= len(lines):
        raise ValueError("Could not find column header line after distance matrix header")
    col_header_line = lines[j].strip()

    # Find indices line (next non-blank)
    k = j + 1
    while k < len(lines) and lines[k].strip() == "":
        k += 1
    if k >= len(lines):
        raise ValueError("Could not find indices line after column header")
    indices_line = lines[k].strip()

    # Data lines start after indices line
    data_start = k + 1
    matrix_lines = []
    idx = data_start
    while idx < len(lines) and len(matrix_lines) < n:
        line = lines[idx].strip()
        if line != "":
            matrix_lines.append(line)
        idx += 1
    if len(matrix_lines) != n:
        raise ValueError(f"Expected {n} data lines for distance matrix, found {len(matrix_lines)}")

    # Build symmetric distance matrix
    dist = np.zeros((n, n), dtype=float)
    for i, line in enumerate(matrix_lines):
        # Extract all numbers (floats) from the line
        nums = [float(match.group()) for match in re.finditer(r'[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?', line)]
        # The first number is the atom index (i+1), skip it
        if len(nums) < 1:
            raise ValueError(f"No numbers found in distance matrix line: {line}")
        dist_nums = nums[1:]  # distances to columns 0..i
        if len(dist_nums) < i + 1:
            # If not enough, take the last i+1 numbers if possible
            dist_nums = dist_nums[-(i+1):] if len(dist_nums) >= i+1 else dist_nums
        for j, val in enumerate(dist_nums[:i+1]):
            dist[i, j] = val
            dist[j, i] = val

    z_mat = {
            'atoms': atoms, 
            'bonds': bonds, 
            'angles': angles
            }

    return atoms, bonds, angles, dist, z_mat

def rmse(true, pred):
    return np.linalg.norm(pred - true)


if __name__ == "__main__":
    example_text = '''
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
'''

    atoms, bonds, angles, dist_matrix = parse_geom(example_text)
    print("atoms:", atoms)
    print("bonds:", bonds)
    print("angles:", angles)
    print("distance matrix:")
    print(dist_matrix)

