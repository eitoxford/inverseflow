# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.
#
# Portions of this file are adapted from the Azula project
# (https://github.com/probabilists/azula), which is licensed under the MIT
# License. Copyright (c) 2024 The Probabilists. See the NOTICE file.

r"""Common layers.

Adapted from:
  - https://github.com/probabilists/azula/blob/master/azula/nn/layers.py
"""

__all__ = [
    "GroupedLinear",
    "ReLU2",
    "SoftClip",
    "SwiGLU",
    "FixedPoint",
]

import math
from collections.abc import Callable

import torch
from azula.nn.utils import promote_dtype
from torch import Tensor


class GroupedLinear(torch.nn.Module):
    r"""Applies independent linear transformations to groups of features.

    The input and output features are split into `groups` groups, similarly to a
    grouped :class:`torch.nn.Conv1d` with kernel size one. Each output group only
    depends on the corresponding input group.

    Arguments:
        in_features: The number of input features :math:`C_i`.
        out_features: The number of output features :math:`C_o`.
        groups: The number of independent feature groups :math:`G`.
        bias: Whether to learn an additive bias.
    """

    def __init__(  # noqa: D107
        self,
        in_features: int,
        out_features: int,
        groups: int = 1,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        assert groups > 0, f"'groups' must be a positive integer, got {groups}"
        assert in_features % groups == 0, (
            f"'in_features' must be divisible by 'groups', got {in_features} and {groups}"
        )
        assert out_features % groups == 0, (
            f"'out_features' must be divisible by 'groups', got {out_features} and {groups}"
        )

        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups

        self.weight = torch.nn.Parameter(
            torch.empty(
                out_features,
                in_features // groups,
                dtype=dtype,
                device=device,
            )
        )

        if bias:
            self.bias = torch.nn.Parameter(
                torch.empty(out_features, dtype=dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters like :class:`torch.nn.Linear` per group."""
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features // self.groups)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The input tensor, with shape :math:`(*, C_i)`.

        Returns:
            The output tensor, with shape :math:`(*, C_o)`.
        """
        if self.groups == 1:
            return torch.nn.functional.linear(x, self.weight, self.bias)

        y = torch.einsum(
            "...gi,gji->...gj",
            x.unflatten(-1, (self.groups, -1)),
            self.weight.unflatten(0, (self.groups, -1)),
        ).flatten(-2)

        if self.bias is not None:
            y = y + self.bias.to(dtype=y.dtype)

        return y

    def extra_repr(self) -> str:
        """Return the module representation."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"groups={self.groups}, bias={self.bias is not None}"
        )


class ReLU2(torch.nn.Module):
    r"""Creates a ReLU² activation layer.

    .. math:: y = \max(x, 0)^2

    References:
        | Primer: Searching for Efficient Transformers for Language Modeling (So et al., 2021)
        | https://arxiv.org/abs/2109.08668
    """

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The input tensor :math:`x`, with shape :math:`(*, C)`.

        Returns:
            The output tensor :math:`y`, with shape :math:`(*, C)`.
        """
        return relu2(x)


def relu2(x: Tensor, /) -> Tensor:
    return torch.nn.functional.relu(x).square()


class SoftClip(torch.nn.Module):
    r"""Creates a soft-clipping layer.

    .. math:: y = c \times \tanh \left( \frac{x}{c} \right)

    Smoothly bounds the input to :math:`(-c, c)`, staying near-identity for
    :math:`|x| \ll c` while saturating large magnitudes without a hard cutoff.

    Arguments:
        cap: The saturation magnitude :math:`c`.
    """

    def __init__(self, cap: float = 10.0) -> None:  # noqa: D107
        super().__init__()

        self.cap = cap

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The input tensor :math:`x`, with shape :math:`(*)`.

        Returns:
            The output tensor :math:`y`, with shape :math:`(*)`.
        """
        return soft_clip(x, cap=self.cap)


@promote_dtype
def soft_clip(x: Tensor, /, cap: float = 10.0) -> Tensor:
    return cap * torch.tanh(x / cap)


class SwiGLU(torch.nn.Module):
    r"""Creates a SwiGLU activation layer.

    .. math:: y = x_1 \times x_2 \times \sigma(x_2)

    References:
        | GLU Variants Improve Transformer (Shazeer, 2020)
        | https://arxiv.org/abs/2002.05202
    """

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The input tensor :math:`x`, with shape :math:`(*, 2C)`.

        Returns:
            The output tensor :math:`y`, with shape :math:`(*, C)`.
        """
        return swiglu(x)


def swiglu(x: Tensor, /) -> Tensor:
    x = x.unflatten(-1, (-1, 2))
    x1, x2 = x[..., 0], x[..., 1]
    return x1 * torch.nn.functional.silu(x2)


class SineEncoding(torch.nn.Module):
    r"""Creates a sinusoidal positional encoding layer.

    .. math::
        e_{2i} & = \sin \left( x \times \omega^\frac{-2i}{D} \right) \\
        e_{2i+1} & = \cos \left( x \times \omega^\frac{-2i}{D} \right)

    References:
        | Attention Is All You Need (Vaswani et al., 2017)
        | https://arxiv.org/abs/1706.03762

    Arguments:
        features: The number of encoding features :math:`D`. Must be even.
        omega: The maximum frequency :math:`\omega`.
    """

    def __init__(self, features: int, omega: float = 1e4) -> None:
        super().__init__()

        assert features % 2 == 0

        self.features = features
        self.omega = omega

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The position :math:`x`, with shape :math:`(*)`.

        Returns:
            The embedding vector :math:`e`, with shape :math:`(*, D)`.
        """
        return sine_encoding(x, features=self.features, omega=self.omega)


@promote_dtype
def sine_encoding(x: Tensor, /, features: int, omega: float = 1e4) -> Tensor:
    x = x.unsqueeze(dim=-1)

    freqs = torch.linspace(0, 1, features // 2, dtype=x.dtype, device=x.device)
    freqs = torch.exp(math.log(1 / omega) * freqs)

    return torch.cat(
        (
            torch.sin(x * freqs),
            torch.cos(x * freqs),
        ),
        dim=-1,
    )


class OneHotEncoding(torch.nn.Module):
    r"""Creates a one-hot encoding layer.

    Arguments:
        num_classes: The number of classes :math:`C`.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()

        self.num_classes = num_classes

    def forward(self, x: Tensor) -> Tensor:
        r"""Forward.

        Arguments:
            x: The class integer index :math:`x`, with shape :math:`(*)`.

        Returns:
            The class one-hot vector, with shape :math:`(*, C)`.
        """
        return torch.nn.functional.one_hot(x, num_classes=self.num_classes)


class FixedPoint(torch.nn.Module):
    r"""Fixed-point solver for a map with a learnable damping factor.

    Iteratively applies a map :math:`f` to a running state :math:`y`, damping each
    update towards the previous state before returning:

    .. math:: z \gets \eta \, f(z) + (1 - \eta) \, z

    where :math:`\eta \in ]0, 1]` is the damping factor.

    Iterations are truncated for backpropagation: all but the last `grad_iterations`
    iterations run under :func:`torch.no_grad`, so gradients only flow through the final
    steps.

    References:
        | Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers (Movahedi et al., 2026)
        | https://arxiv.org/abs/2606.18206

    Arguments:
        damping: The damping factor :math:`\eta` in :math:`]0, 1]`.
        max_iterations: The maximum number of iterations.
        grad_iterations: The number of trailing iterations to backpropagate through.
    """

    def __init__(  # noqa: D107
        self,
        damping: float = 0.5,
        max_iterations: int = 16,
        grad_iterations: int = 1,
    ) -> None:
        super().__init__()

        assert 0.0 < damping <= 1.0, f"'damping' must be in ]0, 1], got {damping}"
        assert 1 <= max_iterations, "`max_iterations` must be at least 1"
        assert 1 <= grad_iterations, "`grad_iterations` must be at least 1"

        self.damping = damping
        self.max_iterations = max_iterations
        self.grad_iterations = grad_iterations

    def forward(
        self, f: Callable[[Tensor], Tensor], z: Tensor, iterations: int | None = None
    ) -> Tensor:  # noqa: ANN001
        r"""Forward.

        Arguments:
            f: The map :math:`z \mapsto f(z)`.
            z: The inital state :math:`z`, with shape :math:`(*, L, C)`.
            iterations: The number of iterations performed. If `None`, use
                `self.max_iterations` instead.

        Returns:
            The final state :math:`z`, with shape :math:`(*, L, C)`.
        """
        eta = torch.as_tensor(self.damping, dtype=z.dtype, device=z.device)

        if iterations is None:
            iterations = self.max_iterations

        with torch.no_grad():
            for _ in range(iterations - min(iterations, self.grad_iterations)):
                z = z + eta * (f(z) - z)

        for _ in range(min(iterations, self.grad_iterations)):
            z = z + eta * (f(z) - z)

        return z
