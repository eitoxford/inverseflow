# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.
#
# Portions of this file are adapted from the Azula project
# (https://github.com/probabilists/azula), which is licensed under the MIT
# License. Copyright (c) 2024 The Probabilists. See the NOTICE file.

r"""Attention layers.

Adapted from:
  - https://github.com/probabilists/azula/blob/master/azula/nn/attention.py
"""

from __future__ import annotations

__all__ = [
    "VarlenInfo",
    "MultiheadSelfAttention",
]

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch
from azula.nn.utils import promote_dtype
from einops import rearrange
from torch import Tensor

from inverseflow.utils.torch import compiler_disable


@cache
def compiled_varlen_attn() -> Callable[..., Tensor]:
    r"""Build the compiled variable-length attention kernel, once.

    Importing `torch.nn.attention.varlen` and compiling take seconds, as both import
    Dynamo and Inductor, so they are deferred until an attention layer is built rather
    than paid by every importer of this module, such as inverse folding. Building it
    outside `forward` keeps the first call out of an enclosing compiled region.
    """
    from torch.nn.attention.varlen import varlen_attn

    @torch.compile(dynamic=True)
    def varlen_attn_cuda(q: Tensor, k: Tensor, v: Tensor, info: VarlenInfo) -> Tensor:
        dtype = q.dtype if q.dtype is torch.float16 else torch.bfloat16

        y = varlen_attn(
            query=q.to(dtype),
            key=k.to(dtype),
            value=v.to(dtype),
            cu_seq_q=info.cu_seqlens,
            cu_seq_k=info.cu_seqlens,
            max_q=info.max_seqlen,
            max_k=info.max_seqlen,
        )

        return y.to(q.dtype)

    return varlen_attn_cuda


@dataclass
class VarlenInfo:
    r"""Metadata describing a packed variable-length batch.

    In variable-length (varlen) mode, the tokens of all sequences in a batch are
    concatenated along a single dimension :math:`T = \sum_i L_i`, removing padding. This
    structure records where each sequence starts and ends, and carries the helpers that
    move between the dense :math:`(B, L, ...)` and packed :math:`(T, ...)` layouts.

    Attributes:
        cu_seqlens: The cumulative sequence lengths, with shape :math:`(B + 1)` and
            integer dtype. `cu_seqlens[i]:cu_seqlens[i + 1]` delimits sequence `i`.
        max_seqlen: The longest sequence length in the batch.
        tot_seqlen: The total number of packed tokens :math:`T`. Stored as a host
            integer so the metadata can be built without a device-to-host
            synchronization at every use.
        token_batch: The sequence each packed token belongs to, with shape :math:`(T)`.
        token_pos: The position of each packed token within its sequence, with shape :math:`(T)`.
    """

    cu_seqlens: Tensor
    max_seqlen: int
    tot_seqlen: int
    token_batch: Tensor
    token_pos: Tensor

    @classmethod
    def from_shape(
        cls,
        batch: int,
        length: int,
        device: torch.device | str | None = None,
    ) -> VarlenInfo:
        r"""Build the varlen metadata for a full (unpadded) batch.

        Arguments:
            batch: The batch size :math:`B`.
            length: The sequence length :math:`L`.
            device: The device of the cumulative sequence lengths. Variable-length
                attention requires this to match the packed tokens (a CUDA device).

        Returns:
            The varlen metadata.
        """
        cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=device) * length

        token_batch = torch.arange(batch, device=device).repeat_interleave(length)
        token_pos = torch.arange(length, device=device).repeat(batch)

        return cls(
            cu_seqlens=cu_seqlens,
            max_seqlen=length,
            tot_seqlen=batch * length,
            token_batch=token_batch,
            token_pos=token_pos,
        )

    @classmethod
    @compiler_disable
    def from_seqlens(cls, seqlens: Tensor) -> VarlenInfo:
        r"""Build the varlen metadata from sequence lengths.

        The token indices are built here, eagerly, rather than on demand. Passing the
        host-side `tot_seqlen` as the `output_size` of a traced `repeat_interleave`
        makes Dynamo lift it to a symbolic integer that Inductor cannot bind to any
        tensor shape, failing codegen with a `NameError`. Building them once also
        spares the repeated work, as the trunk packs and unpacks several tensors per
        forward.

        Arguments:
            seqlens: A batch of sequence lengths, with shape :math:`(B)`.

        Returns:
            The varlen metadata.
        """
        (B,) = seqlens.shape

        seqlens = seqlens.to(dtype=torch.int32)
        cu_seqlens = seqlens.new_zeros(B + 1)
        cu_seqlens[1:] = seqlens.cumsum(dim=0)
        tot_seqlen = seqlens.sum().item()

        token_batch = torch.arange(B, device=seqlens.device)
        token_batch = token_batch.repeat_interleave(seqlens, output_size=tot_seqlen)
        pos_start = cu_seqlens[:-1].repeat_interleave(seqlens, output_size=tot_seqlen)
        token_pos = torch.arange(tot_seqlen, device=seqlens.device) - pos_start

        return cls(
            cu_seqlens=cu_seqlens,
            max_seqlen=seqlens.max().item(),
            tot_seqlen=tot_seqlen,
            token_batch=token_batch,
            token_pos=token_pos,
        )

    @classmethod
    @compiler_disable
    def from_mask(cls, mask: Tensor) -> VarlenInfo:
        r"""Build the varlen metadata from a padding mask.

        The valid tokens of each sequence need not form a contiguous prefix: packing
        gathers them in order at their positions in the mask, wherever the padding is.

        Arguments:
            mask: A boolean padding mask, with shape :math:`(B, L)`.

        Returns:
            The varlen metadata.
        """
        (B, _) = mask.shape

        seqlens = mask.sum(dim=-1, dtype=torch.int32)
        cu_seqlens = seqlens.new_zeros(B + 1)
        cu_seqlens[1:] = seqlens.cumsum(dim=0)

        token_batch, token_pos = torch.nonzero(mask, as_tuple=True)

        return cls(
            cu_seqlens=cu_seqlens,
            max_seqlen=seqlens.max().item(),
            tot_seqlen=token_batch.numel(),
            token_batch=token_batch,
            token_pos=token_pos,
        )

    @classmethod
    def from_any(
        cls,
        mask: Tensor | VarlenInfo | None,
        batch: int,
        length: int,
        device: torch.device | str | None = None,
    ) -> VarlenInfo:
        r"""Build the varlen metadata from whichever padding description is given.

        Arguments:
            mask: Existing varlen metadata, returned as is, a boolean padding mask with shape :math:`(B, L)`, passed to :meth:`from_mask`,
                or `None` for a full batch, built by :meth:`from_shape`.
            batch: The batch size :math:`B`. Only used when `mask` is `None`.
            length: The sequence length :math:`L`. Only used when `mask` is `None`.
            device: The device of the metadata. Only used when `mask` is `None`.

        Returns:
            The varlen metadata.
        """
        if isinstance(mask, VarlenInfo):
            return mask
        elif torch.is_tensor(mask):
            return cls.from_mask(mask)
        else:
            return cls.from_shape(batch, length, device=device)

    def to_mask(self, length: int | None = None) -> Tensor:
        r"""Build the dense padding mask of the batch.

        The mask is `True` exactly at the positions of the packed tokens, which makes
        this the inverse of :meth:`from_mask`.

        Arguments:
            length: The sequence length :math:`L` of the dense mask, which must exceed
                every token position. If `None`, inferred from :attr:`max_seqlen`,
                which only suffices when tokens form a prefix of each sequence.

        Returns:
            A boolean padding mask, with shape :math:`(B, L)` (`True` for real
            tokens).
        """
        batch = self.cu_seqlens.numel() - 1

        if length is None:
            length = self.max_seqlen

        mask = torch.zeros(
            (batch, length),
            dtype=torch.bool,
            device=self.cu_seqlens.device,
        )
        mask[self.token_batch, self.token_pos] = True

        return mask

    def subset(self, keep: Tensor) -> VarlenInfo:
        r"""Restrict the metadata to a subset of its packed tokens.

        The kept tokens retain their original positions within their sequences, so
        the result still packs and unpacks the same dense tensors. However, they need
        not form a contiguous prefix of each sequence anymore, so :attr:`max_seqlen`
        may not cover their positions when inferring a dense length.

        Arguments:
            keep: A boolean mask over the packed tokens, with shape :math:`(T)`.

        Returns:
            The varlen metadata of the kept tokens.
        """
        batch = self.cu_seqlens.numel() - 1

        token_batch = self.token_batch[keep]
        token_pos = self.token_pos[keep]

        seqlens = torch.bincount(token_batch, minlength=batch).to(dtype=torch.int32)
        cu_seqlens = seqlens.new_zeros(batch + 1)
        cu_seqlens[1:] = seqlens.cumsum(dim=0)

        return VarlenInfo(
            cu_seqlens=cu_seqlens,
            max_seqlen=seqlens.max().item(),
            tot_seqlen=token_batch.numel(),
            token_batch=token_batch,
            token_pos=token_pos,
        )

    def repeat(self, repeats: int) -> VarlenInfo:
        r"""Tile the batch, like :meth:`torch.Tensor.repeat` along its first axis.

        Copy :math:`k` of sequence :math:`b` becomes sequence :math:`k B + b`, and its
        packed tokens follow those of all previous copies.

        Arguments:
            repeats: The number of copies :math:`N`.

        Returns:
            The varlen metadata of the :math:`N B` sequences.
        """
        batch = self.cu_seqlens.numel() - 1

        seqlens = torch.diff(self.cu_seqlens).repeat(repeats)
        cu_seqlens = seqlens.new_zeros(repeats * batch + 1)
        cu_seqlens[1:] = seqlens.cumsum(dim=0)

        copies = torch.arange(repeats, device=self.token_batch.device)
        token_batch = (self.token_batch + batch * copies[:, None]).flatten()

        return VarlenInfo(
            cu_seqlens=cu_seqlens,
            max_seqlen=self.max_seqlen,
            tot_seqlen=repeats * self.tot_seqlen,
            token_batch=token_batch,
            token_pos=self.token_pos.repeat(repeats),
        )

    def pack(self, x: Tensor, sequence: bool = True) -> Tensor:
        r"""Pack a (padded) dense batch into the packed varlen layout.

        Arguments:
            x: A dense tensor. If `sequence`, a per-token tensor with shape
                :math:`(B, L, ...)`; otherwise a per-sequence tensor with shape
                :math:`(B, ...)`, whose value is broadcast to every token of its
                sequence.
            sequence: Whether `x` carries a length axis or not.

        Returns:
            The packed tensor, with shape :math:`(T, ...)`.
        """
        if sequence:
            return x[self.token_batch, self.token_pos]
        else:
            return x[self.token_batch]

    def unpack(
        self,
        y: Tensor,
        batch: int | None = None,
        length: int | None = None,
        fill: int | float | bool = 0.0,
    ) -> Tensor:
        r"""Unpack a packed tensor back into the dense layout.

        Arguments:
            y: A packed tensor, with shape :math:`(T, ...)`.
            batch: The batch size :math:`B`.
                If `None`, inferred from :attr:`cu_seqlens`.
            length: The sequence length :math:`L`.
                If `None`, inferred from :attr:`max_seqlen`.
            fill: The filling value for padded positions.

        Returns:
            The dense tensor, with shape :math:`(B, L, ...)`.
        """
        if batch is None:
            batch = self.cu_seqlens.numel() - 1
        if length is None:
            length = self.max_seqlen

        x = y.new_full((batch, length, *y.shape[1:]), fill_value=fill)
        x[self.token_batch, self.token_pos] = y

        return x


class MultiheadSelfAttention(torch.nn.Module):
    r"""Creates a multi-head self-attention layer.

    Arguments:
        channels: The number of channels :math:`H \times C`.
        pos_channels: The number of positional channels :math:`P`.
            Only necessary with RoPE.
        attention_heads: The number of attention heads :math:`H`.
        qkv_bias: Whether to add bias to the query-key-value projection layer or not.
        qk_norm: Whether to use query-key RMS-normalization or not.
        qk_scale: Whether to scale query-key products or not.
        rope: Whether to use rotary positional embedding (RoPE) or not.
        dropout: The dropout rate in :math:`[0, 1]`.
    """

    def __init__(  # noqa: D107
        self,
        channels: int,
        pos_channels: int = 1,
        attention_heads: int = 1,
        qkv_bias: bool = True,
        qk_norm: bool = True,
        qk_scale: bool = False,
        rope: bool = False,
        dropout: float | None = None,
    ) -> None:
        super().__init__()

        assert channels % attention_heads == 0

        self.qkv_proj = torch.nn.Linear(channels, 3 * channels, bias=qkv_bias)
        self.y_proj = torch.nn.Linear(channels, channels, bias=False)

        if qk_norm:
            self.qk_norm = torch.nn.RMSNorm(
                channels // attention_heads,
                elementwise_affine=False,
            )
        else:
            self.qk_norm = torch.nn.Identity()

        if qk_scale:
            self.qk_log_scale = torch.nn.Parameter(torch.zeros(attention_heads))
        else:
            self.qk_log_scale = None

        if rope:
            self.theta_proj = RoPEProjection(pos_channels, channels // 2)
        else:
            self.theta_proj = None

        self.heads = attention_heads
        self.dropout = 0.0 if dropout is None else dropout
        self.varlen_attn = compiled_varlen_attn()

    def forward(
        self,
        x: Tensor,
        pos: Tensor | None = None,
        mask: Tensor | VarlenInfo | None = None,
    ) -> Tensor:
        r"""Forward.

        A :class:`VarlenInfo` mask triggers packed variable-length attention, and
        anything else uses dense scaled dot-product attention.

        In dense mode, tokens are batched and padded: :math:`x` has shape
        :math:`(*, L, H \times C)` and `mask` is a dense attention mask.

        In variable-length mode, the tokens of all sequences are packed along a single
        dimension :math:`T`, so :math:`x` has shape :math:`(T, H \times C)` and `mask`
        is a :class:`VarlenInfo` describing the sequence boundaries. This path requires
        a CUDA device and half-precision (fp16/bf16) compute.

        Arguments:
            x: The input tokens :math:`x`, with shape :math:`(*, L, H \times C)`
                (dense) or :math:`(T, H \times C)` (varlen).
            pos: Optional position vectors :math:`p`, with shape :math:`(*, L, P)`
                (dense) or :math:`(T, P)` (varlen).
            mask: Optional dense attention mask broadcasting with shape
                :math:`(*, H, L, L)`, or a :class:`VarlenInfo`.

        Returns:
            The ouput tokens :math:`y`, with the same shape as :math:`x`.
        """
        varlen = isinstance(mask, VarlenInfo)

        if varlen and self.training:
            assert self.dropout == 0.0, "packed attention does not support dropout"

        qkv = self.qkv_proj(x)
        if varlen:
            q, k, v = rearrange(qkv, "T (n H C) -> n T H C", n=3, H=self.heads)
        else:
            q, k, v = rearrange(qkv, "... L (n H C) -> n ... H L C", n=3, H=self.heads)
        q, k = self.qk_norm(q), self.qk_norm(k)

        if self.qk_log_scale is not None:
            if varlen:
                log_scale = self.qk_log_scale[None, :, None]
            else:
                log_scale = self.qk_log_scale[:, None, None]
            q = qk_scale(q, log_scale)

        if self.theta_proj is not None:
            theta = self.theta_proj(pos)
            if varlen:
                theta = rearrange(theta, "T (H C) -> T H C", H=self.heads)
            else:
                theta = rearrange(theta, "... L (H C) -> ... H L C", H=self.heads)
            q, k = apply_rope(q, k, theta)

        if varlen:
            y = self.varlen_attn(q=q, k=k, v=v, info=mask)
            y = rearrange(y, "T H C -> T (H C)")
        else:
            y = torch.nn.functional.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            y = rearrange(y, "... H L C -> ... L (H C)")

        y = self.y_proj(y)

        return y


@promote_dtype
def qk_scale(q: Tensor, log_scale: Tensor) -> Tensor:
    return q * torch.exp(log_scale)


@promote_dtype
def theta_project(
    pos: Tensor, log_magnitude: Tensor, direction: Tensor, eps: float = 1e-6
) -> Tensor:
    magnitude = torch.exp(log_magnitude)
    direction = direction * torch.rsqrt(
        torch.sum(
            torch.square(direction),
            dim=-1,
            keepdim=True,
        )
        + eps
    )

    with torch.autocast(device_type=pos.device.type, enabled=False):
        return torch.einsum("j,ji,...i->...j", magnitude, direction, pos)


class RoPEProjection(torch.nn.Module):
    """Learnable RoPE angle projection."""

    def __init__(
        self,
        pos_channels: int,
        out_channels: int,
        init_magnitude: float = 1e-2,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        self.log_magnitude = torch.nn.Parameter(
            math.log(init_magnitude) * torch.rand(out_channels)
        )

        self.direction = torch.nn.Parameter(
            torch.nn.functional.one_hot(
                torch.arange(out_channels) % pos_channels,
                num_classes=pos_channels,
            )
            + 1e-2 * torch.randn(out_channels, pos_channels)
        )

        self.eps = eps

    def forward(self, pos: Tensor) -> Tensor:
        return theta_project(pos, self.log_magnitude, self.direction, eps=self.eps)


@promote_dtype
def apply_rope(q: Tensor, k: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
    r"""Rotate query and key vectors.

    References:
        | RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)
        | https://arxiv.org/abs/2104.09864

        | Rotary Position Embedding for Vision Transformer (Heo et al., 2024)
        | https://arxiv.org/abs/2403.13298

    Arguments:
        q: The query vectors :math:`q`, with shape :math:`(*, C)`.
        k: The key vectors :math:`k`, with shape :math:`(*, C)`.
        theta: Rotary angles, with shape :math:`(*, C / 2)`.

    Returns:
        The rotated query and key vectors, with shape :math:`(*, C)`.
    """
    q = q.unflatten(-1, (-1, 2))
    k = k.unflatten(-1, (-1, 2))

    q_real, q_imag = q[..., 0], q[..., 1]
    k_real, k_imag = k[..., 0], k[..., 1]

    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    q = torch.stack(
        (
            q_real * cos_theta - q_imag * sin_theta,
            q_real * sin_theta + q_imag * cos_theta,
        ),
        dim=-1,
    ).flatten(-2)

    k = torch.stack(
        (
            k_real * cos_theta - k_imag * sin_theta,
            k_real * sin_theta + k_imag * cos_theta,
        ),
        dim=-1,
    ).flatten(-2)

    return q, k
