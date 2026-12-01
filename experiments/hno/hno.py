
"""
CCSD(T)/CBS ~ CCSD/CBS + (CCSD(T)/SBS - CCSD/SBS)
"""

from typing import Dict, List, Tuple, Iterable

from utils import *
from Molecule import *


def estimate(e_cbs, p_sbs, e_sbs):
    delta = p_sbs - e_sbs
    estimate = e_cbs + delta
    return estimate


structure_files = ['CCSD_PVDZ.txt', 'CCSD_PVTZ.txt', 'CCSD_T_PVDZ.txt', 'CCSD_T_PVTZ.txt']

inputs = []
for file in structure_files:
    with open('structures/' + file, 'r') as f:
        inputs.append(f.read())

"""
each struct has
  1) list of atoms  (len = n)
  2) list of bonds  (len = n-1)
  3) list of angles (len = n-2)
"""
structs = [parse_geom(i) for i in inputs]

mols = [Molecule(len(struct[0]), struct[0], struct[1], struct[2], struct[3]) for struct in structs]

ccsd_pvdz = mols[0]
ccsd_pvtz = mols[1]
ccsd_t_pvdz = mols[2]
ccsd_t_pvtz = mols[3]

y = ccsd_t_pvtz.dist_mat
y_hat = estimate(ccsd_pvtz.dist_mat, ccsd_t_pvdz.dist_mat, ccsd_pvdz.dist_mat)

print(f'true distance matrix\n{y}')
print(f'estimated distance matrix\n{y_hat}')
print(f'rmse\n{rmse(y, y_hat)}')


