import numpy as np

def zmat_to_xyz(zmat):
    """
    Convert a Z-matrix (dict) to Cartesian coordinates.

    Parameters
    ----------
    zmat : dict
        Must contain the keys:
        - 'atoms' : list of atom symbols/labels (length N)
        - 'bonds' : list of N-1 bond lengths   ; bonds[i] = distance atom[i+1]-atom[i]
        - 'angles': list of N-2 bond angles (degrees) ; angles[i] = angle atom[i+2]-atom[i+1]-atom[i]
        - 'diheds': list of N-3 dihedral angles (degrees) ; diheds[i] = dihedral atom[i+3]-atom[i+2]-atom[i+1]-atom[i]

    Returns
    -------
    xyz : list of np.ndarray (shape (N,3))
        Cartesian coordinates in the same order as zmat['atoms'].
    """
    symbols = zmat['atoms']
    bonds   = zmat.get('bonds', [])
    angles  = zmat.get('angles', [])
    diheds  = zmat.get('diheds', [])

    N = len(symbols)
    if N == 0:
        return []

    # Prepare coordinate list
    xyz = [np.zeros(3) for _ in range(N)]

    # Atom 0: origin
    xyz[0] = np.array([0.0, 0.0, 0.0])

    if N >= 2:
        # Atom 1: on +x axis
        xyz[1] = np.array([bonds[0], 0.0, 0.0])

    if N >= 3:
        # Atom 2: in xy-plane
        b12 = bonds[1]
        a012 = np.radians(angles[0])          # angle 0-1-2 in radians
        # Place atom 2 relative to atom 1 with positive y
        dx = -b12 * np.cos(a012)              # component along -x (toward atom 0)
        dy =  b12 * np.sin(a012)              # component along +y
        xyz[2] = xyz[1] + np.array([dx, dy, 0.0])

    if N >= 4:
        # For each subsequent atom i (i >= 3) build a local frame from i-3,i-2,i-1
        for i in range(3, N):
            bi   = bonds[i-1]                 # bond to atom i-1
            ai   = np.radians(angles[i-2])    # angle i-2 - i-1 - i
            ti   = np.radians(diheds[i-3])    # dihedral i-3 - i-2 - i-1 - i

            r_im3 = xyz[i-3]   # atom i-3
            r_im2 = xyz[i-2]   # atom i-2
            r_im1 = xyz[i-1]   # atom i-1

            # Unit vector along bond (i-2)->(i-1)
            ex = r_im1 - r_im2
            ex_norm = np.linalg.norm(ex)
            if ex_norm == 0:
                raise ValueError(f"Zero-length bond between atoms {i-2} and {i-1}")
            ex = ex / ex_norm

            # Normal to plane (i-3)-(i-2)-(i-1)
            v1 = r_im3 - r_im2
            v2 = r_im1 - r_im2
            n = np.cross(v1, v2)
            n_norm = np.linalg.norm(n)
            if n_norm == 0:
                raise ValueError(f"Atoms {i-3},{i-2},{i-1} are collinear; cannot define a dihedral")
            ez = n / n_norm                     # unit normal

            ey = np.cross(ez, ex)               # completes right‑handed set

            # Displacement from atom i-1 to atom i
            term1 = -np.cos(ai) * ex
            term2 = np.sin(ai) * (np.cos(ti) * ey + np.sin(ti) * ez)
            d = bi * (term1 + term2)

            xyz[i] = xyz[i-1] + d

    return xyz


def xyz_to_int(xyz):
    """
    Convert Cartesian coordinates to Z‑matrix‑style internal coordinates.

    Parameters
    ----------
    xyz : list or np.ndarray of shape (N,3)
        Cartesian coordinates (same order as the atoms in the original Z‑matrix).

    Returns
    -------
    internal : dict
        {
            'atoms'  : None,               # caller must supply the atom list if needed
            'bonds'  : list of length N-1   ; bonds[i] = distance atom[i] - atom[i-1]
            'angles' : list of length N-2   ; angles[i] = angle atom[i]-atom[i-1]-atom[i-2] (degrees)
            'diheds' : list of length N-3   ; diheds[i] = dihedral atom[i]-atom[i-1]-atom[i-2]-atom[i-3] (degrees)
        }
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be a list/array of shape (N,3)")
    N = xyz.shape[0]

    bonds   = []
    angles  = []
    diheds  = []

    for i in range(N):
    # ----- consecutive bonds (Z‑matrix style) -----
        bonds.append(np.linalg.norm(xyz[i] - xyz[i-1]))

    # ----- consecutive angles (Z‑matrix style) -----
        v1 = xyz[i-2] - xyz[i-1]   # (i-1) -> (i-2)
        v2 = xyz[i]   - xyz[i-1]   # (i-1) -> i
        cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_theta = max(-1.0, min(1.0, cos_theta))   # clamp for safety
        angles.append(np.degrees(np.arccos(cos_theta)))

    # ----- consecutive dihedrals (Z‑matrix style) -----
        a, b, c, d = xyz[i-3], xyz[i-2], xyz[i-1], xyz[i]

        ba = a - b          # b -> a
        cb = b - c          # c -> b
        dc = c - d          # d -> c

        n1 = np.cross(ba, cb)   # normal to plane a-b-c
        n2 = np.cross(cb, dc)   # normal to plane b-c-d

        n1_norm = np.linalg.norm(n1)
        n2_norm = np.linalg.norm(n2)
        if n1_norm == 0 or n2_norm == 0:
            torsion = 0.0               # degenerate (collinear) case
        else:
            # unit vector along central bond b-c (direction c->b)
            cb_hat = cb / np.linalg.norm(cb)
            # triple product gives the sign
            triple = np.dot(np.cross(n1, n2), cb_hat)
            dot_n1n2 = np.dot(n1, n2)
            torsion = np.degrees(np.arctan2(triple, dot_n1n2))
        diheds.append(torsion)

    # re-order lists
    bonds.append(bonds.pop(0))
    for i in range(2): angles.append(angles.pop(0))
    for i in range(3): diheds.append(diheds.pop(0))
    

    # Atom symbols are not present in Cartesian coordinates; leave as None.
    internal = {
        'atoms' : None,
        'bonds' : bonds,
        'angles': angles,
        'diheds': diheds
    }
    return internal

def zmat_to_int(zmat):
    xyz = zmat_to_xyz(zmat)
    ints = xyz_to_int(xyz)
    ints['atoms'] = zmat['atoms']
    return ints
