# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

r"""Residue-local reference frames for backbone geometry.

A frame is a rigid transformation :math:`(t, R)` attached to a residue, built from its
N, CA, and C atoms. Expressing coordinates in such a frame makes them invariant to
global rotations and translations of the structure, which is what lets a model condition
on geometry without seeing absolute positions.
"""

from __future__ import annotations

__all__ = [
    "from_frame",
    "gram_schmidt",
    "residue_frame",
    "to_frame",
]

import torch
from torch import Tensor


def gram_schmidt(u1: Tensor, u2: Tensor) -> Tensor:
    r"""Build a right-handed orthonormal basis from two vectors.

    The first basis vector is `u1` normalized, the second is the component of `u2`
    orthogonal to it, and the third completes a right-handed triple.

    Arguments:
        u1: The first vector, with shape :math:`(*, 3)`.
        u2: The second vector, with shape :math:`(*, 3)`. Must not be colinear with
            `u1`.

    Returns:
        The orthonormal basis, with shape :math:`(*, 3, 3)`, whose rows are the basis
        vectors.
    """
    eps = torch.finfo(u1.dtype).eps

    e1 = u1 / torch.linalg.vector_norm(u1, dim=-1, keepdim=True).clip(min=eps)

    e2 = u2 - torch.einsum("...i,...i,...j->...j", u2, e1, e1)
    e2 = e2 / torch.linalg.vector_norm(e2, dim=-1, keepdim=True).clip(min=eps)

    e3 = torch.linalg.cross(e1, e2, dim=-1)

    return torch.stack((e1, e2, e3), dim=-2)


def residue_frame(backbone: Tensor) -> tuple[Tensor, Tensor]:
    r"""Return the local frame defined by a residue's N, CA, and C atoms.

    The frame is centered at CA. Its first axis points from CA to N, its second axis
    lies in the N-CA-C plane, and its third axis completes a right-handed basis.

    Arguments:
        backbone: Atom coordinates whose first three atoms are N, CA, and C, with shape
            :math:`(*, A, 3)` and :math:`A \geq 3`.

    Returns:
        The frame origin, with shape :math:`(*, 1, 3)`, and orthonormal basis, with
        shape :math:`(*, 3, 3)`.
    """
    n, ca, c = backbone[..., 0, :], backbone[..., 1, :], backbone[..., 2, :]

    return ca[..., None, :], gram_schmidt(n - ca, c - ca)


def to_frame(x: Tensor, origin: Tensor, basis: Tensor) -> Tensor:
    r"""Express global coordinates in a local frame.

    .. math:: y = R (x - t)

    Arguments:
        x: Global coordinates, with shape :math:`(*, A, 3)`.
        origin: The frame origin :math:`t`, with shape :math:`(*, 1, 3)`.
        basis: The frame orthonormal basis :math:`R`, with shape :math:`(*, 3, 3)`.

    Returns:
        The frame-relative coordinates :math:`y`, with the shape of `x`.
    """
    return torch.einsum("...aj,...ij->...ai", x - origin, basis)


def from_frame(y: Tensor, origin: Tensor, basis: Tensor) -> Tensor:
    r"""Express local-frame coordinates back in the global frame.

    .. math:: x = R^T y + t

    Arguments:
        y: Frame-relative coordinates, with shape :math:`(*, A, 3)`.
        origin: The frame origin :math:`t`, with shape :math:`(*, 1, 3)`.
        basis: The frame orthonormal basis :math:`R`, with shape :math:`(*, 3, 3)`.

    Returns:
        The global coordinates :math:`x`, with the shape of `y`.
    """
    return torch.einsum("...ai,...ij->...aj", y, basis) + origin
