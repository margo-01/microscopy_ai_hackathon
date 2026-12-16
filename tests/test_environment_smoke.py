"""Small environment checks; these do not load the dataset or train a model."""

import numpy as np
import scipy
import skimage
import sklearn
import spglib
from pymatgen.core import Lattice, Structure


def test_core_scientific_environment() -> None:
    """Verify numerical, image, symmetry, and structure libraries import and interoperate."""
    image = np.zeros((8, 8), dtype=np.float32)
    image[4, 4] = 1.0
    assert image.shape == (8, 8)

    structure = Structure(Lattice.cubic(3.0), ["Si"], [[0.0, 0.0, 0.0]])
    cell = (structure.lattice.matrix, structure.frac_coords, structure.atomic_numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=0.01)

    assert dataset is not None
    assert int(dataset.number) == 221
    assert scipy.__version__
    assert skimage.__version__
    assert sklearn.__version__
