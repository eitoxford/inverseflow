# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.
#
# Portions of this file are adapted from the Azula project
# (https://github.com/probabilists/azula), which is licensed under the MIT
# License. Copyright (c) 2024 The Probabilists. See the NOTICE file.

r"""Diffusion Transformer (DiT) building blocks.

Adapted from:
  - https://github.com/probabilists/azula/blob/master/azula/nn/dit.py
"""

__all__ = [
    "DiTBlock",
]

from typing import Literal

import torch
from azula.nn.utils import checkpoint
from einops.layers.torch import Rearrange
from torch import Tensor

from .attention import MultiheadSelfAttention, VarlenInfo
from .layers import GroupedLinear, ReLU2, SwiGLU


class DiTBlock(torch.nn.Module):
    r"""Creates a modulated DiT block module.

    Arguments:
        channels: The number of channels :math:`C`.
        mod_features: The number of modulating features :math:`D`.
        ffn_factor: The channel factor in the FFN.
        ffn_groups: The number of independent channel groups in the FFN.
        ffn_activation: The activation function in the FFN.
        dropout: The residual dropout rate in :math:`[0, 1]`.
        checkpointing: Whether to use activation checkpointing or not.
        kwargs: Keyword arguments passed to :class:`MultiheadSelfAttention`.
    """

    def __init__(  # noqa: D107
        self,
        channels: int,
        mod_features: int,
        ffn_factor: int = 4,
        ffn_groups: int = 1,
        ffn_activation: Literal["relu", "relu2", "silu", "swiglu"] = "silu",
        dropout: float | None = None,
        checkpointing: bool = False,
        **kwargs,  # noqa: ANN003
    ) -> None:
        super().__init__()

        self.checkpointing = checkpointing

        # Ada-Norm Zero
        self.norm = torch.nn.RMSNorm(channels, elementwise_affine=False)

        self.ada_zero = torch.nn.Sequential(
            torch.nn.Linear(mod_features, 6 * channels),
            Rearrange("... (n C) -> n ... C", n=6),
        )
        self.ada_zero[-2].weight.data.mul_(1e-2)
        self.ada_zero[-2].bias.data.zero_()

        # MSA
        self.msa = MultiheadSelfAttention(channels, **kwargs)

        # FFN
        activation_factor = 1

        if ffn_activation == "relu":
            activation = torch.nn.ReLU()
        elif ffn_activation == "relu2":
            activation = ReLU2()
        elif ffn_activation == "silu":
            activation = torch.nn.SiLU()
        elif ffn_activation == "swiglu":
            activation = SwiGLU()
            activation_factor = 2
        else:
            raise NotImplementedError(f"Unknown activation '{ffn_activation}'.")

        self.ffn = torch.nn.Sequential(
            GroupedLinear(
                in_features=channels,
                out_features=ffn_factor * activation_factor * channels,
                groups=ffn_groups,
            ),
            activation,
            GroupedLinear(
                in_features=ffn_factor * channels,
                out_features=channels,
                groups=ffn_groups,
            ),
        )

        # Dropout
        if dropout is None:
            self.dropout = torch.nn.Identity()
        else:
            self.dropout = torch.nn.Dropout(dropout)

        self._register_load_state_dict_pre_hook(self._load_legacy_ffn)

    @staticmethod
    def _load_legacy_ffn(state: dict[str, Tensor], prefix: str, *args) -> None:  # noqa: ANN002
        legacy = f"{prefix}ffn.3."
        for key in [key for key in state if key.startswith(legacy)]:
            state[key.replace(legacy, f"{prefix}ffn.2.", 1)] = state.pop(key)

    def _forward(
        self,
        x: Tensor,
        mod: Tensor,
        pos: Tensor | None = None,
        mask: Tensor | VarlenInfo | None = None,
    ) -> Tensor:
        a1, b1, c1, a2, b2, c2 = self.ada_zero(mod)

        x = x + c1 * self.dropout(self.msa((a1 + 1) * self.norm(x) + b1, pos, mask))
        x = x + c2 * self.dropout(self.ffn((a2 + 1) * self.norm(x) + b2))

        return x

    def forward(
        self,
        x: Tensor,
        mod: Tensor,
        pos: Tensor | None = None,
        mask: Tensor | VarlenInfo | None = None,
    ) -> Tensor:
        r"""Forward.

        Arguments:
            x: The input tokens :math:`x`, with shape :math:`(*, L, C)`.
            mod: The modulation vector, broadcasting with shape :math:`(*, L, D)`.
            pos: The postition coordinates, with shape :math:`(*, L, N)`.
            mask: The attention mask, broadcasting with shape :math:`(*, H, L, L)`.

        Returns:
            The ouput tokens :math:`y`, with shape :math:`(*, L, C)`.
        """
        if self.checkpointing:
            return checkpoint(self._forward, reentrant=not self.training)(
                x, mod, pos, mask
            )
        else:
            return self._forward(x, mod, pos, mask)
