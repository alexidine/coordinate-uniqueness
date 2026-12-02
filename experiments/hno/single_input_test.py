
from utils import parse_geom
from util_coordinate_conversion import zmat_to_xyz, xyz_to_int

"""
tasks:
    - parse an input file
    - save the zmat to a dictionary
    - from the zmat, calculate the non-specified redundant coords
"""

path = 'structures/CCSD_T_PVTZ.txt'

with open(path, 'r') as f:
    struct_data = parse_geom(f.read())

zmat = {'idx':      [i for i in range(len(struct_data[0]))], 
        'atoms':    struct_data[0], 
        'bonds':    struct_data[1], 
        'angles':   struct_data[2], 
        'diheds':   []
}

print('# --------- ZMAT --------- #')
for k, v in zmat.items():
    print(f'{k}: {v}')
print()

xyz = zmat_to_xyz(zmat)

print('# ---------- XYZ ------------ #')
print(xyz)
print()

ints = xyz_to_int(xyz)
ints['atoms'] = zmat['atoms']

print('# ---------- INTS --------- #')
for k, v in ints.items():
    print(f'{k}: {v}')
print()
