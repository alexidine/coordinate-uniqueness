import numpy as np

class Mol:

    def __init__(self, theory, zmat, distmat):
        """
        parameters
        ----------
        theory: str
        zmat: dict
            required keys:
                - 'atoms'    : element symbol or atom label
                - 'bonds'    : distance from atom[i]-atom[i-1]
                - 'angles'   : angle (deg) for atom[i]-atom[i-1]-atom[i-2]
                - 'diheds'   : dihedral for atom[i]-atom[i-1]-atom[i-2]-atom[i-3]
        distmat: np.ndarray
        """
        self.n_atoms = len(zmat['atoms'])
        self.atoms = zmat['atoms']
        self.theory = theory

        self.zmat = zmat

        self.dist = distmat

        self.ints = None # all redundant internal coords
        self.intmat = None

    def set_ints(self, ints):
        self.ints = ints
        self.intmat = np.asarray((ints['bonds'], ints['angles'], ints['diheds']))

    def get_zmat_ints(self):
        """
        get the 3N-6 internal coords defined by the Z-matrix

        Returns
        -------
        coords : List[float]
        labels : List[str]
            - the labels for each coordinate
        """
        coords = []
        labels = []

        if self.n_atoms >= 2:
            coords += self.zmat['bonds']
            for i in range(len(self.zmat['bonds'])):
                labels.append('R' + self.atoms[i] + self.atoms[i+1])

        if self.n_atoms >= 3:
            coords += self.zmat['angles']
            for i in range(len(self.zmat['angles'])):
                labels.append('A' + self.atoms[i] + self.atoms[i+1] + self.atoms[i+2])

        if self.n_atoms >= 4:
            coords += self.zmat['diheds']
            for i in range(len(self.zmat['diheds'])):
                labels.append('D' + self.atoms[i] + self.atoms[i+1] + self.atoms[i+2] + self.atoms[i+3])

        return coords, labels


    def __repr__(self):
        out = ['# ---------------------------------------------- #']
        out.append(f'{self.n_atoms} atoms: {"".join(self.atoms)}')
        out.append('# ---------------------------------------------- #\n')

        out.append(f'Optimized at {self.theory} level of theory')
        
        out.append(f'\n# Z-MATRIX')
        for k, v in self.zmat.items():
            out.append(f'{k} : {v}')

        out.append(f'\n# INTERATOMIC DISTANCE MATRIX')
        out.append(str(self.dist))

        out.append(f'\n# REDUNDANT INTERNAL COORDS')
        for k, v in self.ints.items():
            out.append(f'{k} : {v}')

        return '\n'.join(out)
