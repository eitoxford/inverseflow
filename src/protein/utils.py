# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""NumPy helpers for Biotite annotation arrays."""

import numpy as np


def same_as_previous(value: np.ndarray) -> np.ndarray:
    """Return the mask of rows equal to their predecessor.

    Arguments:
        value: Array with shape :math:`(N, *)`. Rows are equal when all their elements
            are.

    Returns:
        A boolean mask with shape :math:`(N)`, false for the first row.
    """
    same = np.zeros(len(value), dtype=bool)
    same[1:] = np.all(value[1:] == value[:-1], axis=tuple(range(1, value.ndim)))
    return same


def run_zip(*columns: np.ndarray) -> zip:
    """Zip the rows of equal-length array columns, skipping rows equal to their predecessor.

    Atom-site columns such as chain IDs change rarely, such that iterating over their
    runs instead of their rows avoids a Python loop over every atom.
    """
    first, *_ = columns
    same = np.ones(len(first), dtype=bool)
    for column in columns:
        same &= same_as_previous(column)
    return zip(*(column[~same].tolist() for column in columns), strict=True)
