import numpy as np
import os

from mol import Mol
from util_parse import parse_input
from util_coordinate_conversion import zmat_to_int

pdir = 'structures'
files = ['CCSD_PVDZ.txt', 'CCSD_PVTZ.txt', 'CCSD_T_PVDZ.txt', 'CCSD_T_PVTZ.txt']

data = []
for file in files:
    with open(os.path.join(pdir, file), 'r') as f:
        data.append(Mol(*parse_input(f.read())))

for i in data:
    i.ints = zmat_to_int(i.zmat)

lld = data[0]
hld = data[1]
llt = data[2]
hlt = data[3]

print(hld.get_zmat_ints())

