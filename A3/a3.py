import sys

import numpy as np
import warp as wp
from PIL import Image

device = "cpu"


# reflected indexing
@wp.func
def reflect(x: int, n: int):
    if x < 0:
        x = -x
    if x >= n:
        x = 2 * n - 2 - x
    return x