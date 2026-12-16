# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

r"""Message-passing neural networks for directed node-edge graphs."""

from __future__ import annotations

__all__ = [
    "MPNN",
    "MPNNBlock",
]

from typing import Literal

import torch
from azula.nn.utils import promote_dtype
from torch import Tensor, nn

from .layers import SwiGLU, soft_clip


class MPNNBlock(nn.Module):
    r"""Update node and edge tokens with local message passing.

    Each directed edge produces a message from its source to its target node. Messages
    are aggregated at targets, then edges are updated from their ordered endpoints.

    With sum aggregation, the messages incoming to a node are summed. With attention
    aggregation, each edge also produces one logit per head, the logits are normalized
    with a softmax over the edges incoming to the same node, and each head of the
    messages is averaged with its weights. The logits are soft-clipped to
    :math:`(-c, c)` and initialized to zero, such that attention starts as mean
    aggregation.

    Arguments:
        channels: The number of node and edge channels :math:`C`.
        freeze_edges: Whether to keep edge tokens fixed or not.
        aggregation: The aggregation of incoming messages.
        heads: The number of attention heads :math:`H`, which must divide :math:`C`.
            Only used with attention aggregation.
        softclip: The saturation magnitude :math:`c` of the attention logits. Only used
            with attention aggregation.
        dropout: The residual dropout rate in :math:`[0, 1]`.
    """

    def __init__(  # noqa: D107
        self,
        channels: int,
        freeze_edges: bool = False,
        aggregation: Literal["sum", "attention"] = "sum",
        heads: int = 1,
        softclip: float = 30.0,
        dropout: float | None = None,
    ) -> None:
        super().__init__()

        if aggregation == "sum":
            heads = 0
        elif aggregation == "attention":
            assert channels % heads == 0, f"{heads} heads do not divide {channels} channels"  # fmt: skip
        else:
            raise NotImplementedError(f"Unknown '{aggregation}' aggregation.")

        self.freeze_edges = freeze_edges
        self.aggregation = aggregation
        self.heads = heads
        self.softclip = softclip

        self.message_ffn = nn.Sequential(
            nn.RMSNorm(3 * channels, elementwise_affine=False),
            nn.Linear(3 * channels, 2 * channels),
            SwiGLU(),
            nn.Linear(channels, (1 if freeze_edges else 2) * channels + heads),
        )
        self.message_ffn[-1].weight.data.mul_(1e-1)
        self.message_ffn[-1].bias.data.zero_()
        if self.aggregation == "attention":
            self.message_ffn[-1].weight.data[-heads:].zero_()

        self.node_ffn = nn.Sequential(
            nn.RMSNorm(channels, elementwise_affine=False),
            nn.Linear(channels, 2 * channels),
            SwiGLU(),
            nn.Linear(channels, channels),
        )
        self.node_ffn[-1].weight.data.mul_(1e-1)
        self.node_ffn[-1].bias.data.zero_()

        if dropout is None:
            self.dropout = nn.Identity()
        else:
            self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_tokens: Tensor,
        edge_tokens: Tensor,
        edges: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Update tokens over directed (dest, source) edge indices."""
        T, C = node_tokens.shape
        i, j = edges

        outputs = self.message_ffn(
            torch.cat(
                (
                    node_tokens[i],
                    edge_tokens,
                    node_tokens[j],
                ),
                dim=-1,
            )
        ).to(dtype=node_tokens.dtype)

        messages, outputs = outputs[..., :C], outputs[..., C:]

        if self.freeze_edges:
            edge_updates = None
        else:
            edge_updates, outputs = outputs[..., :C], outputs[..., C:]

        if self.aggregation == "attention":
            node_updates = attention_aggregate(
                messages,
                outputs,
                index=i,
                segments=T,
                cap=self.softclip,
            )
        else:
            node_updates = sum_aggregate(messages, index=i, segments=T)

        node_updates = self.node_ffn(node_tokens + node_updates)
        node_tokens = node_tokens + self.dropout(node_updates)

        if not self.freeze_edges:
            edge_tokens = edge_tokens + self.dropout(edge_updates)

        return node_tokens, edge_tokens


@promote_dtype
def sum_aggregate(messages: Tensor, *, index: Tensor, segments: int) -> Tensor:
    r"""Sum messages over the rows that share the same index.

    Arguments:
        messages: The messages, with shape :math:`(E, C)`.
        index: The segment index of each row, with shape :math:`(E)`.
        segments: The number of segments :math:`N`.

    Returns:
        The aggregated messages, with shape :math:`(N, C)`.
    """
    _, C = messages.shape

    sums = messages.new_zeros(segments, C)
    sums.index_add_(0, index, messages)

    return sums


@promote_dtype
def attention_aggregate(
    messages: Tensor,
    logits: Tensor,
    *,
    index: Tensor,
    segments: int,
    cap: float = 30.0,
) -> Tensor:
    r"""Average messages over the rows that share the same index, per head.

    Arguments:
        messages: The messages, with shape :math:`(E, C)`.
        logits: The attention logits, with shape :math:`(E, H)`.
        index: The segment index of each row, with shape :math:`(E)`.
        segments: The number of segments :math:`N`.
        cap: The saturation magnitude of the logits soft clip.

    Returns:
        The aggregated messages, with shape :math:`(N, C)`.
    """
    _, H = logits.shape

    weights = segment_softmax(logits, index, segments, cap=cap)
    messages = messages.unflatten(-1, (H, -1)) * weights[..., None]
    messages = messages.flatten(-2)

    return sum_aggregate(messages, index=index, segments=segments)


def segment_softmax(
    logits: Tensor,
    index: Tensor,
    segments: int,
    cap: float = 30.0,
) -> Tensor:
    r"""Normalize soft-clipped logits with a softmax over rows that share an index.

    The logits are soft-clipped to :math:`(-c, c)` before exponentiation. In single
    precision, :math:`c` should not exceed 80 to prevent overflow and underflow.

    Arguments:
        logits: The logits, with shape :math:`(E, H)`.
        index: The segment index of each row, with shape :math:`(E)`.
        segments: The number of segments :math:`N`.
        cap: The saturation magnitude :math:`c` of the soft clip.

    Returns:
        The weights, with shape :math:`(E, H)`. The weights of a segment sum to one.
    """
    _, H = logits.shape

    weights = torch.exp(soft_clip(logits, cap=cap))

    sums = weights.new_zeros(segments, H)
    sums.index_add_(0, index, weights)

    return weights / sums[index]


class MPNN(nn.Module):
    r"""Stack message-passing blocks over node and edge tokens.

    Arguments:
        channels: The number of node and edge channels :math:`C`.
        blocks: The number of message-passing rounds.
        freeze_edges: Whether to keep edge tokens fixed across all blocks.
        aggregation: The aggregation of incoming messages.
        heads: The number of attention heads :math:`H`.
        softclip: The saturation magnitude of the attention logits.
        dropout: The residual dropout rate in :math:`[0, 1]`.
    """

    def __init__(  # noqa: D107
        self,
        channels: int = 256,
        blocks: int = 3,
        freeze_edges: bool = False,
        aggregation: Literal["sum", "attention"] = "sum",
        heads: int = 1,
        softclip: float = 30.0,
        dropout: float | None = None,
    ) -> None:
        super().__init__()

        self.blocks = nn.ModuleList(
            MPNNBlock(
                channels,
                freeze_edges=freeze_edges,
                aggregation=aggregation,
                heads=heads,
                softclip=softclip,
                dropout=dropout,
            )
            for _ in range(blocks)
        )

    def forward(
        self,
        node_tokens: Tensor,
        edge_tokens: Tensor,
        edges: Tensor,
    ) -> tuple[Tensor, Tensor]:
        r"""Update and return node and edge tokens."""
        for block in self.blocks:
            node_tokens, edge_tokens = block(node_tokens, edge_tokens, edges)

        return node_tokens, edge_tokens
