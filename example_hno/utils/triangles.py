import numpy as np

def cos_rule(side_1: float, side_2: float, angle: float) -> float:
    return np.sqrt(side_1**2 + side_2**2 - 2*side_1*side_2*np.cos(angle))
