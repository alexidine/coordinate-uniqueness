
# approx: CCSD(T)/cc-pVTZ ~ CCSD/cc-PVTZ + CCSD(T)/cc-pVDZ - CCSD/cc-pVDZ

import numpy as np

from utils import *
from Molecule import Molecule

structure_files = ['CCSD_PVDZ.txt', 'CCSD_PVTZ.txt', 'CCSD_T_PVDZ.txt', 'CCSD_T_PVTZ.txt']

inputs = []

for file in structure_files:
    with open('structures/' + file, 'r') as f:
        inputs.append(f.read())

# each struct has
#   1) tuple for (RNH, RNO, AHNO)
#   2) tuple for lower triangular interatom dist
structs = [parse_nh3_ccsd_input(i) for i in inputs]

ccsd_pvdz = structs[0]
ccsd_pvtz = structs[1]
ccsd_t_pvdz = structs[2]
ccsd_t_pvtz = structs[3]

print(ccsd_pvdz)

atoms = ['H', 'N', 'O']
