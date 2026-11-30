from typing import Dict, List, Tuple, Iterable

from utils import *
from Molecule import Molecule

structure_files = ['CCSD_PVDZ.txt', 'CCSD_PVTZ.txt', 'CCSD_T_PVDZ.txt', 'CCSD_T_PVTZ.txt']

inputs = []

for file in structure_files:
    with open('structures/' + file, 'r') as f:
        inputs.append(f.read())

# each struct has
#   1) tuple for (RNH, RNO, AHNO)
#   2) tuple for low:er triangular interatom dist
structs = [parse_geom(i) for i in inputs]


def parse_structs(struct: (List[str], List[float], List[float], np.ndarray)) -> Molecule:
    mol = Molecule(len(struct[0]), struct[0])
    mol.bonds = struct[1]
    mol.angles = struct[2]
    mol.ref_dist_mat = struct[3]
    return mol

ccsd_pvdz = parse_structs(structs[0])
ccsd_pvtz = parse_structs(structs[1])
ccsd_t_pvdz = parse_structs(structs[2])
ccsd_t_pvtz = parse_structs(structs[3])

x = [ccsd_pvtz, ccsd_t_pvdz, ccsd_pvdz]

for x_i in x:
    x_i._calculate_dist_mat()


def rmse(y, x):
    pass
    return np.sqrt()

