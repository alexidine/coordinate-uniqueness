import re
import numpy as np

def parse_input(text: str):
    """
    Extract theory, z‑matrix connectivity, and interatomic distance matrix from a text block.

    Parameters
    ----------
    text : str
        Input text containing theory line, z‑matrix, variable assignments,
        and interatomic distance matrix.

    Returns
    -------
    theory : str
        Level of theory (e.g., "CCSD/cc-pVDZ", "CCSD(T)/cc-pVTZ") with no spaces.
    zmat : dict
        Dictionary with keys:
        - 'atoms' : list of atom symbols (length N)
        - 'bonds' : list of N‑1 bond lengths (float)
        - 'angles': list of N‑2 bond angles in degrees (float)
        - 'diheds': list of N‑3 dihedral angles in degrees (float)
    distmat : np.ndarray of shape (N, N)
        Symmetric interatomic distance matrix (float).
    """
    lines = [line.rstrip('\n') for line in text.splitlines()]
    n_lines = len(lines)

    # 1. Find theory line: first non‑empty line containing a '/'
    theory_line = None
    for line in lines:
        if line.strip() and '/' in line:
            theory_line = line.strip()
            break
    if theory_line is None:
        raise ValueError("Theory line not found")
    # Remove optional "frozen-core " prefix and all spaces
    if theory_line.startswith("frozen-core "):
        theory_line = theory_line[len("frozen-core "):]
    theory = theory_line.replace(" ", "")

    # Helper: check if a stripped line starts with an element symbol
    def starts_with_element(s):
        return re.match(r'^[A-Z][a-z]?', s) is not None

    # 2. Locate the z‑matrix start (first element line after theory line)
    theory_idx = None
    for i, line in enumerate(lines):
        if line.strip() == theory_line:
            theory_idx = i
            break
    if theory_idx is None:  # fallback: first line with '/'
        for i, line in enumerate(lines):
            if '/' in line:
                theory_idx = i
                break
    zmat_start = None
    for i in range(theory_idx + 1, n_lines):
        if starts_with_element(lines[i].strip()):
            zmat_start = i
            break
    if zmat_start is None:
        raise ValueError("Z‑matrix start not found")

    # 3. Collect consecutive z‑matrix lines (starting with element symbol)
    zmat_lines = []
    for i in range(zmat_start, n_lines):
        stripped = lines[i].strip()
        if stripped == '':
            if zmat_lines:  # stop at first blank line after we have content
                break
            else:
                continue
        if not starts_with_element(stripped):
            break
        zmat_lines.append(lines[i])

    # 4. Parse z‑matrix lines to get atom list and variable names
    atoms = []
    bond_vars = []   # for atoms 2..N
    angle_vars = []  # for atoms 3..N
    dihed_vars = []  # for atoms 4..N
    for idx, line in enumerate(zmat_lines):
        tokens = line.split()
        if not tokens:
            continue
        atom = tokens[0]
        atoms.append(atom)
        if idx == 0:
            continue  # first atom: no internal coordinates
        elif idx == 1:  # second atom: bond
            if len(tokens) >= 3:
                bond_var = tokens[2].rstrip('*')
                bond_vars.append(bond_var)
            else:
                raise ValueError(f"Invalid z‑matrix line: {line}")
        elif idx == 2:  # third atom: bond + angle
            if len(tokens) >= 5:
                bond_var = tokens[2].rstrip('*')
                angle_var = tokens[4].rstrip('*')
                bond_vars.append(bond_var)
                angle_vars.append(angle_var)
            else:
                raise ValueError(f"Invalid z‑matrix line: {line}")
        else:  # fourth and later: bond + angle + dihedral
            if len(tokens) >= 7:
                bond_var = tokens[2].rstrip('*')
                angle_var = tokens[4].rstrip('*')
                dihed_var = tokens[6].rstrip('*')
                bond_vars.append(bond_var)
                angle_vars.append(angle_var)
                dihed_vars.append(dihed_var)
            else:
                raise ValueError(f"Invalid z‑matrix line: {line}")

    # 5. Read variable assignments (lines with '=') between units line and matrix header
    var_map = {}
    units_idx = None
    for i, line in enumerate(lines):
        if "All units below" in line:
            units_idx = i
            break
    if units_idx is None:
        for i, line in enumerate(lines):
            if "units below" in line:
                units_idx = i
                break
    assign_start = units_idx + 1 if units_idx is not None else 0
    matrix_header_idx = None
    for i in range(assign_start, n_lines):
        if "Interatomic distance matrix" in lines[i]:
            matrix_header_idx = i
            break
    for i in range(assign_start, matrix_header_idx if matrix_header_idx is not None else n_lines):
        line = lines[i].strip()
        if '=' not in line:
            continue
        left, right = line.split('=', 1)
        var_name = left.strip().rstrip('*')
        value_str = right.strip()
        try:
            var_map[var_name] = float(value_str)
        except ValueError:
            pass  # ignore non‑numeric assignments

    # 6. Build lists of bond lengths, angles, dihedrals from variable map
    bonds = [var_map[v] for v in bond_vars]
    angles = [var_map[v] for v in angle_vars]
    diheds = [var_map[v] for v in dihed_vars]

    # 7. Parse the interatomic distance matrix (lower triangular)
    N = len(atoms)
    distmat = np.zeros((N, N), dtype=float)
    if matrix_header_idx is not None:
        row_idx = 0
        for i in range(matrix_header_idx + 1, n_lines):
            stripped = lines[i].strip()
            if stripped == '':
                continue
            if not starts_with_element(stripped):
                # skip non‑element lines (like column headers) until we have started reading data
                continue
            # Extract all numbers from the line
            floats = []
            for token in stripped.split():
                try:
                    floats.append(float(token))
                except ValueError:
                    pass
            if not floats:
                continue
            # Expect row_idx+1 numbers (lower triangular including diagonal)
            if len(floats) != row_idx + 1:
                # If not, take first row_idx+1 numbers
                floats = floats[:row_idx + 1]
            for col, val in enumerate(floats):
                distmat[row_idx][col] = val
                distmat[col][row_idx] = val
            row_idx += 1
            if row_idx >= N:
                break

    # 8. Return results
    zmat_dict = {
        'atoms': atoms,
        'bonds': bonds,
        'angles': angles,
        'diheds': diheds
    }
    return theory, zmat_dict, distmat


# ----------------------------------------------------------------------
# Simple self-test
if __name__ == "__main__":
    example = """frozen-core CCSD / cc-pVDZ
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
    theory, zmat, dist = parse_input(example)
    print("Theory:", theory)
    print("Zmat:", zmat)
    print("Distance matrix:\n", dist)
    # Expected values
    assert theory == "CCSD/cc-pVDZ"
    assert zmat['atoms'] == ['H', 'N', 'O']
    assert abs(zmat['bonds'][0] - 1.068634284571351) < 1e-12
    assert abs(zmat['bonds'][1] - 1.210626131709865) < 1e-12
    assert abs(zmat['angles'][0] - 107.85425338632452) < 1e-12
    assert zmat['diheds'] == []
    assert abs(dist[0,1] - 1.06864) < 1e-5
    assert abs(dist[0,2] - 1.84415) < 1e-5
    assert abs(dist[1,2] - 1.21063) < 1e-5
    print("All tests passed.")
