# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""InverseFlow inference with Assignment Flow Matching."""

from __future__ import annotations

__all__ = [
    "GraphInfo",
    "InverseFlow",
    "InverseFlowConfig",
    "ifold_infer",
    "ifold_parser",
    "ifold_run",
    "encode_candidate_sequences",
    "score_sequences",
    "iscore_parser",
    "iscore_run",
    "load_inverse_flow",
    "load_structure",
    "loss_weight",
    "sample_assignment_flow",
    "assignment_flow_matching_loss",
    "alpha_schedule",
]

import argparse
import csv
import json
import logging
import math
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

# registers torch.ops.pyg.knn (linux/cuda only)
import numpy as np
import pyg_lib  # noqa: F401
import torch
import torch.nn.functional as F
import yaml
from azula.nn.utils import promote_dtype, skip_init
from biotite.sequence.io.fasta import FastaFile
from biotite.structure import AtomArray
from einops.layers.torch import Rearrange
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from inverseflow.config import from_dict
from inverseflow.data.frames import residue_frame, to_frame
from inverseflow.data.transforms import (
    AF3_FASTA,
    AF3_TOKEN_TO_CLS,
    AF3_TOKENS,
    ELEMENTS,
    model_to_ifold_target,
    seqres_to_classes,
)
from inverseflow.nn.attention import VarlenInfo
from inverseflow.nn.dit import DiTBlock
from inverseflow.nn.layers import SineEncoding, SoftClip
from inverseflow.nn.mpnn import MPNN, MPNNBlock
from inverseflow.utils.torch import DTYPES, compiler_disable
from protein.io import load_assembly, resolve_format

logger = logging.getLogger(__name__)

# The 20 standard amino acids, the only classes the sampler returns by default. The
# model also predicts UNK, nucleotides and MSK, which are not residues a design holds.
AMINO_ACID_CLASSES = [AF3_TOKEN_TO_CLS[token] for token in AF3_TOKENS[:20]]


@dataclass
class GraphInfo(VarlenInfo):
    r"""Packed variable-length metadata extended with graph connectivity.

    The packed node axis holds the :math:`T` residue tokens described by the inherited
    attributes, followed by the :math:`T_c` context atoms described by `context`.

    Attributes:
        edges: Directed residue-to-residue `(dest, source)` index pairs, with
            shape :math:`(2, E)`. Both endpoints index the packed residue axis.
        context_edges: Directed edges touching at least one context atom, with
            shape :math:`(2, E_c)`, indexing the full encoder node axis. Empty
            when the graph has no context edges.
        tot_nodes: The total number of packed nodes :math:`T + T_c`. Stored as a host
            integer, like `tot_seqlen`.
        context: The packed variable-length metadata of the context atoms, or `None`
            when the graph has no context atoms. Atoms dropped by `context_max_distance`
            are left out, so its tokens need not form a prefix
            of each sequence.
        context_anchors: The packed index of the residue nearest to each context atom,
            with shape :math:`(T_c)`, or `None` when the graph has no context atoms.
    """

    edges: Tensor
    tot_nodes: int
    context: VarlenInfo | None = None
    context_anchors: Tensor | None = None
    context_edges: Tensor | None = None

    def repeat(self, repeats: int) -> GraphInfo:
        r"""Tile the batch, like :meth:`VarlenInfo.repeat`, edges included.

        The packed node axis keeps the residue tokens of every copy first, followed by
        the context atoms of every copy, so that the graph of copy :math:`k` is that of
        the original with its residue and context indices shifted by :math:`k T` and
        :math:`k T_c`, respectively.

        Arguments:
            repeats: The number of copies :math:`N`.

        Returns:
            The packed graph metadata of the :math:`N B` sequences.
        """
        T = self.tot_seqlen
        T_c = self.tot_nodes - T

        copies = torch.arange(repeats, device=self.edges.device)[:, None, None]
        edges = (self.edges + copies * T).transpose(0, 1).flatten(1)
        shift = torch.where(
            self.context_edges < T,
            copies * T,
            (repeats - 1) * T + copies * T_c,
        )
        context_edges = (self.context_edges + shift).transpose(0, 1).flatten(1)

        if self.context is None:
            context, context_anchors = None, None
        else:
            context = self.context.repeat(repeats)
            context_anchors = (self.context_anchors + copies[:, 0] * T).flatten()

        return GraphInfo(
            **vars(VarlenInfo.repeat(self, repeats)),
            edges=edges,
            context_edges=context_edges,
            tot_nodes=repeats * self.tot_nodes,
            context=context,
            context_anchors=context_anchors,
        )

    def repeat_tokens(self, tokens: Tensor, repeats: int) -> Tensor:
        r"""Tile packed node tokens to match the node axis of :meth:`repeat`.

        Arguments:
            tokens: The packed node tokens, with shape :math:`(T + T_c, *)` or
                :math:`(T, *)`, residue tokens first.
            repeats: The number of copies :math:`N`.

        Returns:
            The packed node tokens, with shape :math:`(N (T + T_c), *)` or
            :math:`(N T, *)`.
        """
        return self._repeat_split(tokens, self.tot_seqlen, repeats)

    def repeat_edge_tokens(self, tokens: Tensor, repeats: int) -> Tensor:
        r"""Tile packed edge tokens to match the edges of :meth:`repeat`.

        Arguments:
            tokens: The packed edge tokens, with shape :math:`(E + E_c, *)` or
                :math:`(E, *)`, ordered as `edges` followed by `context_edges`.
            repeats: The number of copies :math:`N`.

        Returns:
            The packed edge tokens, with shape :math:`(N (E + E_c), *)` or
            :math:`(N E, *)`.
        """
        return self._repeat_split(tokens, self.edges.shape[1], repeats)

    @staticmethod
    def _repeat_split(tokens: Tensor, split: int, repeats: int) -> Tensor:
        ones = (1,) * (tokens.ndim - 1)

        return torch.cat(
            (
                tokens[:split].repeat(repeats, *ones),
                tokens[split:].repeat(repeats, *ones),
            )
        )


@dataclass(kw_only=True)
class InverseFlowConfig:
    """Configuration for the InverseFlow encoder and denoising decoder."""

    num_classes: int = 32
    state_repr: Literal[
        "prob",
        "log_prob",
        "centered_log_prob",
        "log_likelihood",
    ] = "prob"
    alpha_repr: Literal["log_one_minus_alpha", "log_alpha"] = "log_one_minus_alpha"
    pair_radius: float = 16.0  # angstrom
    pair_max_neighbors: int = 48
    pair_clip_offset: int | None = None
    pair_edge_repr: Literal["local", "global", "distance"] = "local"
    context_max_neighbors: int = 16
    context_max_distance: float | None = None  # angstrom
    hid_channels: int = 128
    mpnn_aggregation: Literal["sum", "attention"] = "sum"
    mpnn_heads: int = 4
    mpnn_softclip: float = 30.0
    encoder_blocks: int = 6
    decoder_blocks: int = 6
    decoder_heads: int = 4
    decoder_kind: Literal["mpnn", "hybrid"] = "mpnn"
    decoder_keep_context: bool = False
    dropout: float | None = None
    logits_softclip: float = 20.0
    likelihood_skip: bool = False

    def __post_init__(self) -> None:  # noqa: D105
        if self.decoder_kind == "hybrid" and self.decoder_keep_context:
            raise ValueError("the hybrid decoder cannot keep context atoms")

    def build(self) -> InverseFlow:  # noqa: D102
        return InverseFlow(**asdict(self))


class InverseFlow(nn.Module):
    r"""Predict residue posterior logits for the Assignment Flow Matching sampler.

    The decoder parameterizes the categorical denoising posterior
    :math:`Q_\theta(y_i \mid x_\alpha, b_{1:L}, c)` at each residue :math:`i`.
    Here :math:`x_\alpha` is the noisy sequence on the multi-simplex,
    :math:`b_{1:L}` the target backbone and :math:`c` its molecular context.

    The assignment interpolant connects base noise to a vertex on each residue's
    probability simplex over :math:`K` classes. The encoder applies message passing to the
    backbone and molecular context. The decoder reuses the encoded graph features
    throughout sampling and adds embeddings of the noisy simplex state and the
    assignment coefficient at each step.

    The manuscript checkpoint uses local-frame edges, up to 32 incoming residue
    neighbors and 16 incoming context neighbors per node, a 16 Å edge radius, and
    a 12 Å context cutoff. It uses six attention-aggregation MPNN blocks in each
    stage. The decoder drops context nodes and embeds the centered, rescaled
    log-likelihood of the noisy state and log-corruption :math:`\log(1 - \alpha)`.
    Checkpoints can also select a decoder that retains context nodes or alternates
    message passing with full-attention DiT blocks.

    Arguments:
        num_classes: The size :math:`K` of the residue vocabulary.
        state_repr: The representation of the simplex point fed to the decoder.
        alpha_repr: The scalar representation of the coefficient :math:`\alpha` fed
            to the decoder's time embedding.
        pair_radius: The CA-CA cutoff, in angstrom, beyond which no edge is created.
        pair_max_neighbors: The maximum number of incoming neighbors per residue.
        pair_clip_offset: The magnitude to which the relative residue offset of an edge
            is clipped, or `None` to leave it unclipped.
        pair_edge_repr: The geometric representation of an edge.
        context_max_neighbors: The maximum number of incoming context-atom neighbors
            per node.
        context_max_distance: The distance, in angstrom, to the nearest CA beyond which
            a context atom is dropped, or `None` to keep every context atom. A distance
            of zero drops every context atom without computing any distance.
        hid_channels: The number of node and edge channels.
        mpnn_aggregation: The aggregation of incoming messages in every MPNN block.
        mpnn_heads: The number of attention heads of the MPNN blocks with attention
            aggregation.
        mpnn_softclip: The saturation magnitude of the attention logits of the MPNN
            blocks with attention aggregation.
        encoder_blocks: The number of backbone-only message-passing rounds.
        decoder_blocks: The number of state-conditioned decoder layers.
        decoder_heads: The number of attention heads in the hybrid decoder.
        decoder_kind: The decoder architecture.
        decoder_keep_context: Whether the decoder keeps the context atoms of the
            encoder graph or drops them, with their incident edges, after the encoder.
            The hybrid decoder cannot keep them.
        dropout: The residual dropout rate in :math:`[0, 1]`.
        logits_softclip: The saturation magnitude of the output soft clip.
        likelihood_skip: Whether to add the exact log-likelihoods of the state to the
            soft-clipped logits.
    """

    def __init__(  # noqa: D107, PLR0913
        self,
        num_classes: int = 32,
        state_repr: Literal[
            "prob",
            "log_prob",
            "centered_log_prob",
            "log_likelihood",
        ] = "prob",
        alpha_repr: Literal["log_one_minus_alpha", "log_alpha"] = "log_one_minus_alpha",
        pair_radius: float = 16.0,  # angstrom
        pair_max_neighbors: int = 48,
        pair_clip_offset: int | None = None,
        pair_edge_repr: Literal["local", "global", "distance"] = "local",
        context_max_neighbors: int = 16,
        context_max_distance: float | None = None,  # angstrom
        hid_channels: int = 128,
        mpnn_aggregation: Literal["sum", "attention"] = "sum",
        mpnn_heads: int = 4,
        mpnn_softclip: float = 30.0,
        encoder_blocks: int = 6,
        decoder_blocks: int = 6,
        decoder_heads: int = 4,
        decoder_kind: Literal["mpnn", "hybrid"] = "mpnn",
        decoder_keep_context: bool = False,
        dropout: float | None = None,
        logits_softclip: float = 20.0,
        likelihood_skip: bool = False,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.state_repr = state_repr
        self.alpha_repr = alpha_repr
        self.likelihood_skip = likelihood_skip
        self.pair_radius = pair_radius
        self.pair_max_neighbors = pair_max_neighbors
        self.pair_clip_offset = pair_clip_offset
        self.pair_edge_repr = pair_edge_repr
        self.context_max_neighbors = context_max_neighbors
        self.context_max_distance = context_max_distance
        self.decoder_kind = decoder_kind
        self.decoder_keep_context = decoder_keep_context

        # residue <- residue (same | other chain), residue <- context,
        # context <- residue, context <- context
        self.edge_type_embedding = nn.Embedding(5, hid_channels)

        # relative offset + 4 x 3 coordinates or 4 x 4 distances
        match pair_edge_repr:
            case "local" | "global":
                edge_features = 1 + 4 * 3
            case "distance":
                edge_features = 1 + 4 * 4
            case _:
                raise NotImplementedError(
                    f"Unknown '{pair_edge_repr}' pair representation."
                )

        self.edge_proj = nn.Sequential(
            SineEncoding(16, omega=1e2),
            Rearrange("... P C -> ... (P C)"),
            nn.Linear(16 * edge_features, hid_channels, bias=False),
        )

        self.class_embedding = nn.Embedding(num_classes, hid_channels)
        self.state_embedding = nn.Linear(num_classes, hid_channels, bias=False)
        self.element_embedding = nn.Embedding(len(ELEMENTS) + 1, hid_channels)
        self.time_embedding = nn.Sequential(
            SineEncoding(hid_channels, omega=1e2),
            nn.Linear(hid_channels, hid_channels),
            nn.SiLU(),
            nn.Linear(hid_channels, hid_channels),
            nn.RMSNorm(hid_channels, elementwise_affine=False),
        )

        mpnn_kwargs = dict(
            aggregation=mpnn_aggregation,
            heads=mpnn_heads,
            softclip=mpnn_softclip,
            dropout=dropout,
        )

        self.encoder = MPNN(
            channels=hid_channels,
            blocks=encoder_blocks,
            **mpnn_kwargs,
        )

        if decoder_kind == "hybrid":
            self.decoder = nn.ModuleList()
            for i in range(decoder_blocks):
                if i % 2 == 0:
                    block = MPNNBlock(channels=hid_channels, **mpnn_kwargs)
                else:
                    block = DiTBlock(
                        channels=hid_channels,
                        mod_features=hid_channels,
                        attention_heads=decoder_heads,
                        dropout=dropout,
                    )
                self.decoder.append(block)
        else:
            self.decoder = MPNN(
                channels=hid_channels,
                blocks=decoder_blocks,
                **mpnn_kwargs,
            )

        self.logits_head = nn.Sequential(
            nn.RMSNorm(hid_channels, elementwise_affine=False),
            nn.Linear(hid_channels, num_classes),
            SoftClip(logits_softclip),
        )

    def forward(
        self,
        x_alpha: Tensor,
        alpha: Tensor,
        backbone: Tensor,
        index: Tensor,
        entity: Tensor,
        info: GraphInfo,
        classes_masked: Tensor | None = None,
        context_coords: Tensor | None = None,
        context_elements: Tensor | None = None,
    ) -> Tensor:
        r"""Predict categorical denoising posterior logits from the noisy sequence.

        Arguments:
            x_alpha: The noisy multi-simplex state :math:`x_\alpha`, with shape :math:`(B, L, K)`.
                Each row is expected to be non-negative and to sum to one.
            alpha: The interpolation coefficient :math:`\alpha` of the noise
                schedule, with shape :math:`(B)` or :math:`()`.
            backbone: The clean N, CA, C, and O coordinates, with shape :math:`(B, L, 4, 3)`.
            index: The residue indices, with shape :math:`(B, L)`.
            entity: The non-negative chain index of each residue, with shape :math:`(B, L)`.
            info: The packed graph metadata, as returned by :meth:`graph`. Its edges
                must have been built from the same `backbone` and `context_coords`.
            classes_masked: The known residue classes, with the `MSK` class at unknown
                positions, with shape :math:`(B, L)`, or `None` if all are unknown.
            context_coords: The non-protein context atom coordinates, with shape :math:`(B, A, 3)`.
            context_elements: The atomic numbers of the context atoms, with shape :math:`(B, A)`.

        Returns:
            The categorical posterior logits, with shape :math:`(B, L, K)`.
        """
        B, L, _ = x_alpha.shape

        node_tokens, edge_tokens = self.encode_backbone(
            backbone=backbone,
            index=index,
            entity=entity,
            info=info,
            classes_masked=classes_masked,
            context_coords=context_coords,
            context_elements=context_elements,
        )

        return self.decode_logits(
            x_alpha,
            alpha,
            node_tokens=node_tokens,
            edge_tokens=edge_tokens,
            info=info,
            batch=B,
            length=L,
        )

    def encode_backbone(
        self,
        backbone: Tensor,
        index: Tensor,
        entity: Tensor,
        info: GraphInfo,
        classes_masked: Tensor | None = None,
        context_coords: Tensor | None = None,
        context_elements: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        r"""Encode backbone geometry independently of the noisy sequence and time.

        Every edge is described by the relative residue offset of its endpoints plus its
        geometry, to which an embedding of its type is added. Depending on
        `pair_edge_repr`, the geometry is

        - `"local"`: the four backbone atoms of the source expressed in the local frame
          of the destination, which is invariant to rotations and translations;
        - `"global"`: the four backbone atoms of the source relative to the CA of the
          destination, in the global orientation, which is invariant to translations
          only and relies on random rotation augmentation to generalize;
        - `"distance"`: the 4 x 4 distance matrix between the backbone atoms of the
          destination and those of the source, which is also invariant to reflections.

        A node is described the same way, as its own self-edge at relative position
        zero, but without type embedding, to which an embedding of its known class, or
        of the `MSK` class if unknown, is added. When `pair_clip_offset` is set to
        :math:`B`, the relative index is clipped to :math:`[-B, B]`, so that
        distant-in-chain pairs are indistinguishable in sequence space and only their
        geometry tells them apart.

        Edges are typed by their (destination, source) node types, residue or context
        atom, and residue-residue edges are further split by whether their endpoints
        belong to the same chain or not.

        A context atom node is initialized from an embedding of its element. Its frame
        takes the orientation of its nearest residue's frame, but is centered at the
        atom itself. As an edge endpoint, it is treated as a degenerate residue whose
        four backbone atoms all coincide with it. Context atoms form their own entity,
        indexed :math:`-1`. Only edges within one chain have a residue offset, as
        offsets between the numberings of different entities are meaningless; other
        edges have it set to zero and are told apart by their type instead.

        Arguments:
            backbone: The clean N, CA, C, and O coordinates, with shape :math:`(B, L, 4, 3)`.
            index: The residue indices, with shape :math:`(B, L)`.
            entity: The non-negative chain index of each residue, with shape :math:`(B, L)`.
            info: The packed graph metadata.
            classes_masked: The known residue classes, with the `MSK` class at unknown
                positions, with shape :math:`(B, L)`, or `None` if all are unknown.
            context_coords: The context atom coordinates, with shape :math:`(B, A, 3)`.
            context_elements: The atomic numbers of the context atoms, with shape :math:`(B, A)`.

        Returns:
            The packed node tokens, with shape :math:`(T + T_c, H)`, residue tokens
            first, and edge tokens, with shape :math:`(E + E_c, H)`, ordered as
            `info.edges` followed by `info.context_edges`. When context atoms are
            discarded, only the :math:`T` residue tokens and :math:`E` residue edge
            tokens.
        """
        if classes_masked is None:
            classes_masked = torch.full_like(index, AF3_TOKEN_TO_CLS["MSK"])

        backbone = info.pack(backbone)
        index = info.pack(index)
        entity = info.pack(entity)
        classes_masked = info.pack(classes_masked)

        origin, basis = residue_frame(backbone)  # (T, 1, 3), (T, 3, 3)

        res_offset = index[:, None] - index[:, None]
        res_features = self.pair_geometry(backbone, backbone, origin, basis)
        res_features = torch.cat((res_offset, res_features), -1)
        res_tokens = self.edge_proj(res_features)
        res_tokens = res_tokens + self.class_embedding(classes_masked)

        if info.context is None:
            # An empty lookup keeps the element embedding in the autograd graph, as DDP
            # expects every parameter to receive a gradient
            context_elements = index.new_zeros(0)
        else:
            context_elements = info.context.pack(context_elements)

        context_tokens = self.element_embedding(context_elements)

        T, H = res_tokens.shape
        _, E = info.edges.shape

        node_tokens = res_tokens.new_zeros((info.tot_nodes, H))
        node_tokens[:T] = res_tokens
        node_tokens[info.tot_nodes - len(context_tokens) :] = context_tokens

        if info.context is None:
            edges = info.edges
            points = backbone
        else:
            context_coords = info.context.pack(context_coords)[:, None]  # (T_c, 1, 3)

            edges = torch.cat((info.edges, info.context_edges), dim=1)
            points = torch.cat((backbone, context_coords.expand(-1, 4, -1)))
            origin = torch.cat((origin, context_coords))
            basis = torch.cat((basis, basis[info.context_anchors]))
            index = torch.cat((index, index.new_zeros(info.context.tot_seqlen)))
            entity = torch.cat(
                (entity, entity.new_full((info.context.tot_seqlen,), -1))
            )

        i, j = edges

        is_context = entity == -1
        is_inter_entity = entity[i] != entity[j]

        edge_types = torch.where(
            is_context[i] | is_context[j],
            1 + 2 * is_context[i].long() + is_context[j].long(),
            is_inter_entity.long(),
        )

        edge_offset = index[i, None] - index[j, None]
        edge_offset = torch.where(edge_types[:, None] > 0, 0, edge_offset)

        if self.pair_clip_offset is not None:
            edge_offset = torch.clip(
                edge_offset,
                min=-self.pair_clip_offset,
                max=self.pair_clip_offset,
            )

        edge_features = self.pair_geometry(points[i], points[j], origin[i], basis[i])
        edge_features = torch.cat((edge_offset, edge_features), -1)
        edge_tokens = self.edge_proj(edge_features)
        edge_tokens = edge_tokens + self.edge_type_embedding(edge_types)

        node_tokens, edge_tokens = self.encoder(node_tokens, edge_tokens, edges)

        if not self.decoder_keep_context:
            node_tokens = node_tokens[:T].clone()
            edge_tokens = edge_tokens[:E].clone()

        return node_tokens, edge_tokens

    def pair_geometry(
        self,
        x_i: Tensor,
        x_j: Tensor,
        origin_i: Tensor,
        basis_i: Tensor,
    ) -> Tensor:
        r"""Describe the geometry of source atoms seen from destination atoms.

        Arguments:
            x_i: The destination atom coordinates, with shape :math:`(*, 4, 3)`.
            x_j: The source atom coordinates, with shape :math:`(*, 4, 3)`.
            origin_i: The destination frame origin, with shape :math:`(*, 1, 3)`.
            basis_i: The destination frame basis, with shape :math:`(*, 3, 3)`.

        Returns:
            The geometric features, with shape :math:`(*, 12)` for `"local"` and
            `"global"` pair edge representations, or :math:`(*, 16)` for `"distance"`.
        """
        match self.pair_edge_repr:
            case "local":
                features = to_frame(x_j, origin_i, basis_i)
            case "global":
                features = x_j - origin_i
            case "distance":
                features = torch.linalg.vector_norm(
                    x_i[..., :, None, :] - x_j[..., None, :, :], dim=-1
                )

        return features.flatten(-2)

    def decode_logits(  # noqa: PLR0912, PLR0913, PLR0915
        self,
        x_alpha: Tensor,
        alpha: Tensor,
        node_tokens: Tensor,
        edge_tokens: Tensor,
        info: GraphInfo,
        batch: int,
        length: int,
    ) -> Tensor:
        r"""Predict categorical denoising posterior logits from cached structure features.

        With the `"prob"` state representation, the simplex point enters as its
        barycentric mixture of the state embeddings, which reduces to a plain embedding
        lookup at a one-hot vertex. With `"log_prob"`, its clipped log-probabilities
        weight the state embeddings instead. With `"centered_log_prob"`, they are first
        centered over the classes, as in the centered log-ratio transform

        .. math:: \log x_i - \frac{1}{K} \sum_j \log x_j ,

        which removes the large offset shared by all classes and makes the weights
        invariant to the normalization of :math:`x_\alpha`.

        With `"log_likelihood"`, the state is built from the log-likelihoods of
        :math:`x_\alpha` under each clean class :math:`k`

        .. math:: - K \log (1 - \alpha x_i) ,

        which are centered and rescaled to have bounded variance as
        :math:`\alpha \to 1`.

        With `likelihood_skip`, the analytical, centered log-likelihood term is
        added to the learned soft-clipped logits.

        The decoder embeds log-corruption :math:`\log(1 - \alpha)` with
        `"log_one_minus_alpha"` and broadcasts it to every residue. This representation
        requires :math:`\alpha < 1`.

        Arguments:
            x_alpha: The noisy multi-simplex state :math:`x_\alpha`, with shape :math:`(B, L, K)`.
            alpha: The interpolation coefficient :math:`\alpha`, with shape
                :math:`(B)` or :math:`()`.
            node_tokens: The packed node tokens, as returned by :meth:`encode_backbone`.
            edge_tokens: The packed edge tokens, as returned by :meth:`encode_backbone`.
            info: The packed graph metadata.
            batch: The batch size :math:`B` of the unpacked output.
            length: The padded residue count :math:`L` of the unpacked output.

        Returns:
            The categorical posterior logits, with shape :math:`(B, L, K)`.
        """
        x_alpha = info.pack(x_alpha)

        T, K = x_alpha.shape

        if alpha.ndim > 0:
            alpha_pack = alpha[info.token_batch, None]
        else:
            alpha_pack = alpha

        log_likelihood = -torch.log1p(-alpha_pack * x_alpha)
        log_likelihood = log_likelihood - log_likelihood.mean(dim=-1, keepdim=True)

        match self.state_repr:
            case "prob":
                state = x_alpha
            case "log_prob":
                state = x_alpha.clip(min=1e-6).log()
            case "centered_log_prob":
                state = x_alpha.clip(min=1e-6).log()
                state = state - state.mean(dim=-1, keepdim=True)
            case "log_likelihood":
                state = (alpha_pack + (1 - alpha_pack) * K) * log_likelihood

        match self.alpha_repr:
            case "log_one_minus_alpha":
                alpha_scalar = torch.log1p(-alpha)
            case "log_alpha":
                alpha_scalar = torch.log(alpha.clip(min=1e-6))

        state_tokens = self.state_embedding(state)
        alpha_tokens = self.time_embedding(alpha_scalar)
        if alpha_tokens.ndim > 1:
            alpha_tokens = alpha_tokens[info.token_batch]

        residue_tokens = state_tokens + alpha_tokens + node_tokens[:T]
        context_tokens = node_tokens[T:]

        if self.decoder_kind == "hybrid":
            node_tokens = residue_tokens

            if node_tokens.is_cuda:
                mask = info
            else:
                mask = info.token_batch[:, None] == info.token_batch[None, :]

            for block in self.decoder:
                if isinstance(block, MPNNBlock):
                    node_tokens, edge_tokens = block(node_tokens, edge_tokens, info.edges)  # fmt: skip
                else:
                    node_tokens = block(node_tokens, mod=alpha_tokens, mask=mask)
        else:
            if len(context_tokens) > 0:
                node_tokens = torch.cat((residue_tokens, context_tokens))
                edges = torch.cat((info.edges, info.context_edges), dim=1)
            else:
                node_tokens = residue_tokens
                edges = info.edges

            node_tokens, _ = self.decoder(node_tokens, edge_tokens, edges)

        logits = self.logits_head(node_tokens[:T])

        if self.likelihood_skip:
            logits = logits + K * log_likelihood

        return info.unpack(logits, batch=batch, length=length)

    @compiler_disable
    def graph(
        self,
        backbone: Tensor,
        mask: Tensor | VarlenInfo | None = None,
        context_coords: Tensor | None = None,
        context_mask: Tensor | VarlenInfo | None = None,
    ) -> GraphInfo:
        r"""Build a directed radius-sparse graph over non-padding residues.

        Padding is removed and a directed neighbor graph is built from CA coordinates,
        keeping at most `pair_max_neighbors` incoming edges per residue and dropping
        both self-edges and edges longer than `pair_radius`. Packing prevents
        cross-sequence edges, so every edge stays within one protein.

        When `context_coords` are given, the context atoms are appended as extra nodes,
        positioned at their own coordinates, whereas residues are positioned at their
        CA. Every node, residue or context atom, then receives at most
        `pair_max_neighbors` edges from residues and `context_max_neighbors` edges from
        context atoms, all within `pair_radius`. The residue nearest to each context
        atom is recorded as its anchor. When `context_max_distance` is set, context
        atoms farther than it from their anchor's CA are dropped before any edge is
        built, which bounds the size of assemblies with extensive non-protein context,
        such as large nucleic acids. When it is zero, the context is ignored altogether
        and the graph has no context atoms.

        Because the graph depends only on the backbone and the context, it can be built
        once and reused across the integration steps of a sampler.

        Arguments:
            backbone: The clean N, CA, C, and O coordinates, with shape :math:`(B, L, 4, 3)`.
            mask: A boolean padding mask with shape :math:`(B, L)` where `False` marks
                padded residues, packed variable-length metadata, or `None` to treat
                every residue as valid.
            context_coords: The context atom coordinates, with shape :math:`(B, A, 3)`,
                or `None` for no context atoms.
            context_mask: A boolean padding mask with shape :math:`(B, A)` where `False`
                marks padded context atoms, packed variable-length metadata, or `None`
                to treat every context atom as valid.

        Returns:
            The packed graph metadata.
        """
        B, L, _, _ = backbone.shape

        info = VarlenInfo.from_any(mask, B, L, device=backbone.device)

        ca = info.pack(backbone[..., 1, :].contiguous())
        cu_ca = info.cu_seqlens.long()

        def safe_knn(
            x: Tensor, y: Tensor, ptr_x: Tensor, ptr_y: Tensor, k: int
        ) -> Tensor:
            """Return packed neighbor edges, including for empty point sets."""
            # PyG's CUDA kernel launches zero blocks for empty queries, raising
            # cudaErrorInvalidValue. Context can be empty before or after distance trimming.
            if len(x) == 0 or len(y) == 0:
                return torch.empty((2, 0), dtype=torch.long, device=x.device)
            return torch.ops.pyg.knn(x, y, ptr_x, ptr_y, k)

        edges = safe_knn(ca, ca, cu_ca, cu_ca, self.pair_max_neighbors)
        edges = edges[:, edges[0] != edges[1]]
        within_radius = (
            torch.linalg.vector_norm(ca[edges[0]] - ca[edges[1]], dim=-1)
            <= self.pair_radius
        )
        edges = edges[:, within_radius]

        if context_coords is not None and self.context_max_distance != 0.0:
            _, A, _ = context_coords.shape

            context = VarlenInfo.from_any(
                context_mask, B, A, device=context_coords.device
            )

            ctx = context.pack(context_coords).to(ca)
            cu_ctx = context.cu_seqlens.long()
            T = info.tot_seqlen

            i, j = safe_knn(ca, ctx, cu_ca, cu_ctx, 1)
            context_anchors = i.new_zeros(context.tot_seqlen)
            context_anchors[i] = j

            if self.context_max_distance is not None:
                distance = torch.full_like(ctx[:, 0], float("inf"))
                distance[i] = torch.linalg.vector_norm(ctx[i] - ca[j], dim=-1)

                keep = distance <= self.context_max_distance
                context = context.subset(keep)
                ctx, context_anchors = ctx[keep], context_anchors[keep]
                cu_ctx = context.cu_seqlens.long()

            ctx_ca = safe_knn(ca, ctx, cu_ca, cu_ctx, self.pair_max_neighbors)
            ca_ctx = safe_knn(ctx, ca, cu_ctx, cu_ca, self.context_max_neighbors)
            ctx_ctx = safe_knn(ctx, ctx, cu_ctx, cu_ctx, self.context_max_neighbors + 1)
            ctx_ctx = ctx_ctx[:, ctx_ctx[0] != ctx_ctx[1]]

            shift = torch.tensor([[T], [0]], device=edges.device)
            context_edges = torch.cat(
                (
                    ctx_ca + shift,
                    ca_ctx + shift.flip(0),
                    ctx_ctx + T,
                ),
                dim=-1,
            )
            nodes = torch.cat((ca, ctx))

            within_radius = (
                torch.linalg.vector_norm(
                    nodes[context_edges[0]] - nodes[context_edges[1]], dim=-1
                )
                <= self.pair_radius
            )
            context_edges = context_edges[:, within_radius]
        else:
            context, context_anchors = None, None
            context_edges = edges.new_empty((2, 0))
            nodes = ca

        return GraphInfo(
            **asdict(info),
            edges=edges,
            tot_nodes=len(nodes),
            context=context,
            context_anchors=context_anchors,
            context_edges=context_edges,
        )


def alpha_schedule(
    t: Tensor,
    num_classes: int,
    schedule: Literal["prob_linear", "prob_square", "entropy_linear"] = "prob_square",
) -> Tensor:
    r"""Map sampling time :math:`t` to the assignment coefficient :math:`\alpha(t)`.

    The give-away probability :math:`G(\alpha)` is the probability that the largest
    entry of :math:`x_\alpha` identifies the target residue. The manuscript's time
    schedule uses the lower bound

    .. math::
        G(\alpha) = \prod_{k=1}^{K-1} \frac{k}{k + 1 - \alpha}
        \geq \alpha^{H_{K-1}}, \qquad
        \alpha(t) = g(t)^{1 / H_{K-1}} ,

    where :math:`H_{K-1}` is the harmonic number for the :math:`K - 1` off-target
    classes. Thus :math:`G(\alpha(t)) \geq g(t)`. Time increases from base noise at
    :math:`t = \alpha = 0` to the target endpoint at :math:`t = \alpha = 1`.

    Arguments:
        t: The sampling time in :math:`[0, 1]`, with any shape.
        num_classes: The size :math:`K` of the residue vocabulary.
        schedule: `"prob_square"` uses the manuscript's :math:`g(t) = t^2`.
            `"prob_linear"` uses :math:`g(t) = t`. The optional `"entropy_linear"`
            schedule uses the approximate entropy fit :math:`\alpha(t) = t^{0.32}`.

    Returns:
        The assignment coefficient :math:`\alpha(t)`, with the shape of `t`.
    """
    if schedule == "prob_linear":
        g_t = t
    elif schedule == "prob_square":
        g_t = t.square()
    elif schedule == "entropy_linear":
        return t.pow(0.32)
    else:
        raise NotImplementedError(f"Unknown '{schedule}' assignment schedule.")

    harmonic = sum(1 / i for i in range(1, num_classes))

    return g_t.pow(1 / harmonic)


@torch.no_grad()
def sample_assignment_flow(  # noqa: PLR0913, PLR0915, PLR0917
    model: InverseFlow,
    backbone: Tensor,
    index: Tensor,
    entity: Tensor,
    mask: Tensor | VarlenInfo | None = None,
    classes_masked: Tensor | None = None,
    context_coords: Tensor | None = None,
    context_elements: Tensor | None = None,
    context_mask: Tensor | VarlenInfo | None = None,
    samples: int = 1,
    temperature: float = 1.0,
    start_temperature: float = 1.0,
    steps: int = 32,
    t_start: float = 0.0,
    t_end: float = 1.0,
    x_start: Tensor | None = None,
    amino_acids_only: bool = True,
    schedule: Literal["prob_linear", "prob_square", "entropy_linear"] = "prob_square",
    solver: Literal["euler", "ab2"] = "ab2",
) -> Tensor:
    r"""Sample residue classes with the assignment flow and an exponential solver.

    The assignment interpolant is :math:`I(\alpha, x_0, x_1) =
    x_0 \oplus (\alpha x_1 + 1 - \alpha)`, where :math:`x_1` stacks the
    residue vertices and :math:`\oplus` is the Aitchison perturbation.
    For the noisy state :math:`x_\alpha = \operatorname{softmax}(\ell_\alpha)`,
    the logit flow from the manuscript is

    .. math:: \partial_\alpha \ell_{\alpha,i} = q_i(\alpha) / (1 - \alpha) ,

    with :math:`q_i(\alpha) = Q_\theta(y_i \mid x_\alpha, b_{1:L}, c)`.
    Sampling integrates from :math:`\alpha = 0` to :math:`\alpha = 1`
    and evaluates the decoder once per step.

    For a step from :math:`a` to :math:`b < 1`, exponential Euler uses
    :math:`\ell_b = \ell_a + h q(a)`, where :math:`h = \log((1-a)/(1-b))`.
    The second-order exponential Adams-Bashforth solver uses the previous prediction
    at :math:`a_1` and adds :math:`d(q(a) - q(a_1))`, where
    :math:`d = ((1-a)h - (b-a)) / (a-a_1)`. Its first step uses Euler.
    At :math:`b = 1`, the softmax limit selects the largest extrapolated
    posterior entry at :math:`\alpha = 1`. The incoming state resolves exact ties
    among posterior maxima.

    When `amino_acids_only` is enabled, the decoder posterior and final classes
    are restricted to the 20 standard amino acids. Known classes in
    `classes_masked` use their one-hot vertex for each flow update. The start
    temperature :math:`T` changes the base draws to
    :math:`\operatorname{Dir}(T^{-2}\mathbf{1})` while keeping the flow map fixed
    at a fixed posterior temperature.

    Arguments:
        model: The InverseFlow denoising classifier.
        backbone: The N, CA, C, and O coordinates, with shape :math:`(B, L, 4, 3)`.
        index: The residue indices, with shape :math:`(B, L)`.
        entity: The non-negative chain index of each residue, with shape :math:`(B, L)`.
        mask: A boolean padding mask with shape :math:`(B, L)`, packed metadata, or `None`.
        classes_masked: Optional known residue classes, with shape :math:`(B, L)`.
            Use the `MSK` class for unknown residues. Known classes condition the
            backbone encoder and are enforced during sampling.
        context_coords: Optional context atom coordinates, with shape :math:`(B, A, 3)`.
        context_elements: Optional context atom atomic numbers, with shape :math:`(B, A)`.
        context_mask: A boolean context padding mask with shape :math:`(B, A)`, packed
            metadata, or `None`.
        samples: The number of sequences :math:`S` to sample per backbone. The graph
            and the backbone encoding are computed once per backbone and shared by its
            samples, which only the decoder tells apart.
        temperature: Optional posterior temperature :math:`\tau > 0`. The manuscript
            uses :math:`\tau = 1` and adjusts the start temperature instead.
        start_temperature: The temperature :math:`T > 0` of the initial noise, drawn
            from :math:`Dir(T^{-2})`. Ignored when `x_start` is given.
        steps: The number of sampling steps.
        t_start: The initial time. At zero the state is base noise.
        t_end: The final time. At one the last step assigns residue classes.
        x_start: Optional simplex state at `t_start`, with shape :math:`(S B, L, K)`.
        amino_acids_only: Whether to sample the 20 standard amino acids only.
        schedule: The time schedule for the assignment coefficient.
        solver: `"ab2"` for exponential Adams-Bashforth or `"euler"` for exponential Euler.

    Returns:
        The sampled residue classes, with shape :math:`(S B, L)`. Sample :math:`k` of
        backbone :math:`b` is at row :math:`k B + b`, as with :meth:`Tensor.repeat`.
    """
    B, L, _, _ = backbone.shape
    S = samples

    origin = model
    if isinstance(origin, DistributedDataParallel):
        origin = origin.module

    K = origin.num_classes

    device = backbone.device
    info = origin.graph(backbone, mask, context_coords, context_mask)

    node_tokens, edge_tokens = origin.encode_backbone(
        backbone=backbone,
        index=index,
        entity=entity,
        info=info,
        classes_masked=classes_masked,
        context_coords=context_coords,
        context_elements=context_elements,
    )

    if S > 1:
        node_tokens = info.repeat_tokens(node_tokens, S)
        edge_tokens = info.repeat_edge_tokens(edge_tokens, S)
        info = info.repeat(S)

    if x_start is None:
        x_alpha = torch.distributions.Dirichlet(
            torch.full((S * B, L, K), start_temperature**-2, device=device)
        ).sample()
    else:
        x_alpha = x_start

    excluded = torch.full((K,), amino_acids_only, dtype=torch.bool, device=device)
    excluded[AMINO_ACID_CLASSES] = False

    if classes_masked is not None:
        classes_masked = classes_masked.repeat(S, 1)
        fixed = classes_masked != AF3_TOKEN_TO_CLS["MSK"]
        q_fixed = F.one_hot(classes_masked, num_classes=K).to(x_alpha)

    times = torch.linspace(t_start, t_end, steps + 1, device=device)
    alphas = alpha_schedule(times, K, schedule=schedule)

    def posterior_logits(x_alpha: Tensor, alpha: Tensor) -> Tensor:
        return origin.decode_logits(
            x_alpha,
            alpha.expand(S * B),
            node_tokens=node_tokens,
            edge_tokens=edge_tokens,
            info=info,
            batch=S * B,
            length=L,
        ).masked_fill(excluded, -torch.inf)

    ell_alpha = torch.log(x_alpha)
    previous = None

    for a, b in zip(alphas[:-1], alphas[1:], strict=True):
        q_a = torch.softmax(posterior_logits(x_alpha, a) / temperature, dim=-1)
        if classes_masked is not None:
            q_a = torch.where(fixed[..., None], q_fixed, q_a)

        last = b >= 1
        h = torch.log1p(-a) - torch.log1p(-b)
        h = torch.where(last, 0, h)

        if solver == "euler" or previous is None:
            q_1 = q_a
            drift = h * q_a
        elif solver == "ab2":
            q_a1, a_1 = previous
            slope = (q_a - q_a1) / (a - a_1)
            q_1 = q_a + (1 - a) * slope
            drift = h * q_1 + (a - b) * slope
        else:
            raise NotImplementedError(f"Unknown '{solver}' solver.")

        previous = (q_a, a)

        argmax = q_1 == q_1.amax(dim=-1, keepdim=True)
        ell_alpha = torch.where(
            last, torch.where(argmax, ell_alpha, -torch.inf), ell_alpha + drift
        )
        x_alpha = torch.softmax(ell_alpha, dim=-1)

    classes = torch.argmax(ell_alpha.masked_fill(excluded, -torch.inf), dim=-1)

    if classes_masked is not None:
        classes = torch.where(fixed, classes_masked, classes)

    return classes


@promote_dtype
def loss_weight(
    alpha: Tensor,
    /,
    *,
    num_classes: int,
    weighting: Literal["entropy_fano", "prob", "prob_sqrt"] | None = "entropy_fano",
    min_weight: float = 0.0,
    max_weight: float = 1e2,
) -> Tensor:
    r"""Weight the denoising cross-entropy at assignment coefficient :math:`\alpha`.

    The give-away probability :math:`G(\alpha) = \prod_{i=1}^{K-1} \frac{i}{i + 1 - \alpha}`
    is the probability that the largest component of :math:`x_\alpha` identifies
    the target. It is :math:`1/K` at :math:`\alpha = 0`.

    With the `"entropy_fano"` weighting,

    .. math:: w(\alpha) = \frac{F(0)}{F(\alpha)} ,

    where :math:`F(0) = \log K` and the Fano bound is

    .. math::
        F(\alpha) = -G(\alpha)\log G(\alpha)
        - (1-G(\alpha))\log\left(\frac{1-G(\alpha)}{K-1}\right) .

    With the `"prob"` and `"prob_sqrt"` weightings,

    .. math:: w(\alpha) = \frac{1 - K^{-\gamma}}{1 - G(\alpha)^\gamma} ,

    where :math:`\gamma = 1` and :math:`\gamma = \frac{1}{2}` respectively.

    The weighting schemes are normalized to one at :math:`\alpha = 0` and are clipped to the range from
    `min_weight` to `max_weight`.

    With `weighting=None`, the weight is one.

    References:
        | Transmission of Information: A Statistical Theory of Communications (Fano, 1961)

    Arguments:
        alpha: The assignment coefficients, with any shape.
        num_classes: The size :math:`K` of the residue vocabulary.
        weighting: The weighting scheme. Defaults to Fano weighting.
        min_weight: The smallest weight. Defaults to zero.
        max_weight: The largest weight, which bounds the weight at low noise.

    Returns:
        The weights, with the shape of `alpha`.
    """
    if weighting is None:
        return torch.ones_like(alpha)

    K = num_classes
    i = torch.arange(1, K, device=alpha.device)

    if weighting == "entropy_fano":
        log_g = -torch.log1p((1 - alpha[..., None]) / i).sum(dim=-1)
        error = -torch.expm1(log_g)
        entropy = -torch.exp(log_g) * log_g - torch.xlogy(error, error / (K - 1))
        weight = math.log(K) / entropy
    elif weighting in ("prob", "prob_sqrt"):
        power = 1.0 if weighting == "prob" else 0.5
        log_g = -torch.log1p((1 - alpha[..., None]) / i).sum(dim=-1)
        error = -torch.expm1(power * log_g)
        weight = (1 - K**-power) / error
    else:
        raise NotImplementedError(f"Unknown '{weighting}' loss weighting.")

    return weight.clip(min=min_weight, max=max_weight)


def assignment_flow_matching_loss(  # noqa: PLR0913
    model: InverseFlow,
    backbone: Tensor,
    classes: Tensor,
    index: Tensor,
    entity: Tensor,
    t: Tensor,
    mask: Tensor | VarlenInfo | None = None,
    classes_masked: Tensor | None = None,
    context_coords: Tensor | None = None,
    context_elements: Tensor | None = None,
    context_mask: Tensor | VarlenInfo | None = None,
    schedule: Literal["prob_linear", "prob_square", "entropy_linear"] = "prob_square",
    weighting: Literal["entropy_fano", "prob", "prob_sqrt"] | None = "entropy_fano",
    min_weight: float = 0.0,
    max_weight: float = 1e2,
    **kwargs,  # noqa: ANN003
) -> tuple[Tensor, dict[str, Tensor]]:
    r"""Compute the assignment flow matching denoising objective.

    For each assembly, :func:`alpha_schedule` maps time :math:`t` to the assignment
    coefficient, capped at :math:`1 - 10^{-4}`. The assignment interpolant
    constructs the noisy sequence from independent base draws
    :math:`x_{0,i} \sim \operatorname{Dir}(\mathbf{1})` and the native residue vertices
    :math:`x_1`:

    .. math:: x_\alpha = I(\alpha, x_0, x_1) = x_0 \oplus (\alpha x_1 + 1 - \alpha) ,

    where :math:`x \oplus z = (x \odot z)/(x \cdot z)` is the Aitchison perturbation.
    Cross-entropy against the native residue identities is averaged over the valid
    residues of each assembly. The assembly losses are weighted by
    :math:`\min(100, w(\alpha))` by default and averaged over the batch.

    Arguments:
        model: The InverseFlow denoising classifier. May be wrapped in
            :class:`DistributedDataParallel`.
        backbone: The clean N, CA, C, and O coordinates, with shape :math:`(B, L, 4, 3)`.
        classes: The clean residue-class targets, with shape :math:`(B, L)`.
        index: The residue indices, with shape :math:`(B, L)`.
        entity: The non-negative chain index of each residue, with shape :math:`(B, L)`.
        t: One time per assembly, with shape :math:`(B)`. The manuscript draws
            :math:`t \sim \mathcal{U}(0, 1)`, with base noise at :math:`t = 0`.
        mask: A boolean padding mask with shape :math:`(B, L)` where `False` marks
            padded residues, packed variable-length metadata, or `None`.
        classes_masked: Optional known residue classes given to the encoder, with the
            `MSK` class at unknown positions, with shape :math:`(B, L)`.
        context_coords: Optional non-protein context atom coordinates, with shape :math:`(B, A, 3)`.
        context_elements: Optional atomic numbers of the context atoms, with shape :math:`(B, A)`.
        context_mask: A boolean padding mask with shape :math:`(B, A)` where `False`
            marks padded context atoms, packed variable-length metadata, or `None`.
        schedule: The assignment schedule. Defaults to the manuscript's quadratic schedule.
        weighting: The scheme computed by :func:`loss_weight`. Defaults to Fano weighting.
        min_weight: The smallest weight of the weighting.
        max_weight: The largest weight of the weighting.
        kwargs: Additional keyword arguments passed to the model.

    Returns:
        The batch mean of weighted per-assembly cross-entropies and auxiliary metrics. The `accuracy` entry is the top-1 recovery rate over the
        non-padding residues and `loss_ce` the unweighted cross-entropy.
    """
    B, L = classes.shape

    if isinstance(mask, VarlenInfo):
        res_mask = mask.to_mask(L)
    elif torch.is_tensor(mask):
        res_mask = mask
    else:
        res_mask = torch.ones_like(classes, dtype=torch.bool)

    origin = model
    if isinstance(origin, DistributedDataParallel):
        origin = origin.module

    K = origin.num_classes

    x_1 = F.one_hot(classes, num_classes=K)
    x_0 = torch.distributions.Dirichlet(
        torch.ones_like(x_1, dtype=backbone.dtype)
    ).sample()

    alpha = alpha_schedule(t, K, schedule=schedule).clip(max=1 - 1e-4)
    alpha_broadcast = alpha[:, None, None]
    x_alpha = x_0 * (alpha_broadcast * x_1 + (1 - alpha_broadcast))
    x_alpha = x_alpha / x_alpha.sum(dim=-1, keepdim=True)

    info = origin.graph(backbone, mask, context_coords, context_mask)
    logits = model(
        x_alpha,
        alpha,
        backbone=backbone,
        index=index,
        entity=entity,
        info=info,
        classes_masked=classes_masked,
        context_coords=context_coords,
        context_elements=context_elements,
        **kwargs,
    )

    count = res_mask.sum(dim=-1).clip(min=1)
    ce = F.cross_entropy(
        logits.flatten(0, 1),
        classes.flatten(),
        reduction="none",
    ).reshape(B, L)
    ce = (ce * res_mask).sum(dim=-1) / count

    weight = loss_weight(
        alpha,
        num_classes=K,
        weighting=weighting,
        min_weight=min_weight,
        max_weight=max_weight,
    )

    loss = (weight * ce).mean()

    correct = (logits.argmax(dim=-1) == classes).to(dtype=logits.dtype)
    accuracy = ((correct * res_mask).sum(dim=-1) / count).mean()

    return loss, {
        "accuracy": accuracy,
        "logits": logits,
        "loss_ce": ce.mean(),
    }


# Measured on an H100 with the 6-block decoder at 64 samples: compiling takes 10 s on
# top of the import of Dynamo, and runs the decoder 2.7 times faster, whereas eager
# decoding takes about 4 microseconds per residue, sample and sampling step.
COMPILE_COST = 12.0  # seconds
COMPILE_SPEEDUP = 2.5
EAGER_COST_PER_UNIT = 4e-6  # seconds


def worth_compiling(residues: int, samples: int, steps: int) -> bool:
    r"""Whether compiling the decoder is expected to pay off.

    The decoder dominates the time of an assembly, and its eager time is about
    proportional to the residues it decodes, times the samples and the sampling steps.
    Compiling pays off when the time it saves exceeds its fixed cost, which is the case
    from about five million units on the reference GPU.

    Arguments:
        residues: The total number of residues to sample, over all assemblies.
        samples: The number of sequences sampled per assembly.
        steps: The number of sampling steps.
    """
    eager_seconds = residues * samples * steps * EAGER_COST_PER_UNIT
    return eager_seconds * (1 - 1 / COMPILE_SPEEDUP) > COMPILE_COST


def residue_keys(
    model: AtomArray,
    target: dict,
    key_source: Literal["author", "label"] = "label",
) -> np.ndarray:
    """Return the key of each target residue, as used by fixed-residue selectors.

    A label key joins the chain ID of the target and the one-based label residue
    number, such as `"A01"` for the first residue of chain `"A0"`. An author key joins
    the author chain ID, the author residue number and the insertion code, such as
    `"A101"` or `"A101A"`. Copies of a chain in an assembly share their author keys.

    Arguments:
        model: The atom array the target was built from, with `auth_asym_id` and
            `auth_seq_id` annotations for author keys.
        target: The target built by :func:`model_to_ifold_target`.
        key_source: Whether to return label or author keys.
    """
    # Label chain ID and residue ID of each target residue
    chain_ids = np.array([target["chain_ids"][e][0] for e in target["entities"]])
    res_ids = (target["indices"] + 1).astype(str)

    if key_source == "label":
        return chain_ids + res_ids

    # Match each target residue to the first atom with the same label chain ID and
    # residue number. The separator distinguishes ("A1", 23) from ("A12", 3).
    atom_key = model.chain_id + ":" + model.res_id.astype(str)
    atom_key, atom_index = np.unique(atom_key, return_index=True)

    res_key = chain_ids + ":" + res_ids
    res_index = atom_index[np.searchsorted(atom_key, res_key)]

    return (
        model.auth_asym_id[res_index]
        + model.auth_seq_id[res_index].astype(str)
        + model.ins_code[res_index]
    )


def load_structure(
    file: str | Path,
    key_source: Literal["author", "label"] = "label",
) -> dict:
    """Parse a structure file into an inverse-folding target, without filtering.

    The first biological assembly of an mmCIF file, or its asymmetric unit if none
    exists, or the asymmetric unit of a PDB file, is converted by
    :func:`model_to_ifold_target`. PDB chain IDs and residue numbers serve as both
    label and author keys. PDB insertion codes are not supported.

    Arguments:
        file: Path to a PDB or mmCIF file.
        key_source: Source of the fixed-residue selector keys.

    Returns:
        The assembly target, or an empty dictionary if the file cannot be parsed.
    """
    fmt = resolve_format(file, None)
    with warnings.catch_warnings(record=True) as caught:
        try:
            model, metadata = load_assembly(
                file,
                return_metadata=True,
                extra_fields=["auth_asym_id", "auth_seq_id"] if fmt == "mmcif" else [],
            )
            if fmt == "pdb":
                model.set_annotation("auth_asym_id", model.chain_id)
                model.set_annotation("auth_seq_id", model.res_id)

            target = model_to_ifold_target(model, metadata, as_array=True)
            target["residue_keys"] = residue_keys(model, target, key_source)
        except Exception as e:  # noqa: BLE001
            logger.error("%s: %s: %s", file, type(e).__name__, e)
            return {}

    for w in caught:
        logger.warning("%s: %s: %s", file, w.category.__name__, w.message)

    return target


def load_inverse_flow(
    artifact: Path,
    device: Literal["cuda", "cpu"] = "cuda",
    compile: bool = False,
) -> InverseFlow:
    """Load an InverseFlow checkpoint and its model configuration.

    With `compile`, only :meth:`InverseFlow.decode_logits` is compiled, as it runs at
    every sampling step whereas the graph and the backbone encoding run once per
    assembly. Its dynamic shapes let one graph serve every assembly size, plus one more
    for assemblies with context atoms.
    """
    logger.info("Loading InverseFlow from %s", artifact)
    with (artifact / "config.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    state = torch.load(artifact / "state.pth", map_location=device)

    # Legacy artifacts embed the interpolation coefficient by its log
    config.setdefault("alpha_repr", "log_alpha")

    # Legacy MPNN decoders always update edges
    if not config.pop("decoder_update_edges", True):
        raise ValueError("decoders with frozen edges are no longer supported")

    # Legacy MPNN decoders keep context atoms, legacy hybrid decoders drop them
    if config.get("decoder_kind", "mpnn") == "mpnn":
        config.setdefault("decoder_keep_context", True)

    # Legacy artifacts embed the state with the class embedding
    if "state_embedding.weight" not in state:
        state["state_embedding.weight"] = state["class_embedding.weight"].mT.contiguous()  # fmt: skip

    with skip_init():
        model = from_dict(InverseFlowConfig, config).build()
    model.load_state_dict(state, assign=True)
    model.eval()

    if compile:
        logger.info("Compiling the decoder")
        model.decode_logits = torch.compile(model.decode_logits, dynamic=True)

    return model


@torch.no_grad()
def ifold_infer(  # noqa: PLR0912, PLR0913, PLR0915
    model: InverseFlow,
    backbone: Tensor,
    index: Tensor,
    entity: Tensor | None = None,
    classes_masked: Tensor | None = None,
    context_coords: Tensor | None = None,
    context_elements: Tensor | None = None,
    max_edges: int | None = None,
    samples: int = 1,
    temperature: float = 1.0,
    start_temperature: float = 1.0,
    steps: int = 32,
    coord_noise: float = 0.0,
    device: Literal["cuda", "cpu"] = "cuda",
    autocast: Literal["float16", "bfloat16"] | None = None,
    seed: int | None = None,
    amino_acids_only: bool = True,
    schedule: Literal["prob_linear", "prob_square", "entropy_linear"] = "prob_square",
    solver: Literal["euler", "ab2"] = "ab2",
) -> Tensor:
    r"""Sample residue classes for one protein assembly.

    With `coord_noise`, every sample is conditioned on its own copy of the backbone,
    perturbed by isotropic Gaussian noise as during training. The context atoms are
    left unperturbed, and the backbone is encoded once per sample instead of once for
    all samples.

    All initial noise states are drawn up front. The samples are decoded in batches
    using `max_edges` as a target edge budget. A single sample can exceed the budget.

    Arguments:
        model: The InverseFlow denoising classifier.
        backbone: The N, CA, C, and O coordinates, with shape :math:`(L, 4, 3)`.
        index: Residue indices, with shape :math:`(L)`.
        entity: Optional chain index of each residue, with shape :math:`(L)`. `None`
            treats all residues as a single chain.
        classes_masked: Optional known residue classes, with the `MSK` class at unknown
            positions, with shape :math:`(L)`. The model should have been trained with some
            residue classes unmasked.
        context_coords: Optional non-protein context atom coordinates, with shape
            :math:`(A, 3)`.
        context_elements: Optional atomic numbers of the context atoms, with shape
            :math:`(A)`. Required when `context_coords` is given.
        max_edges: Edge budget per decoding batch. Each batch contains at least
            one sample. `None` samples all sequences at once.
        samples: Number of sequences to sample :math:`B`.
        temperature: Temperature of the posterior :math:`\tau > 0`. Lower is greedier.
        start_temperature: The temperature :math:`T > 0` of the initial noise, drawn
            from :math:`Dir(T^{-2})`.
        steps: Number of sampling steps.
        coord_noise: Standard deviation, in angstrom, of the Gaussian noise added to
            the backbone coordinates.
        device: Inference device.
        autocast: Optional autocast dtype.
        seed: Optional random seed.
        amino_acids_only: Whether to sample the 20 standard amino acids only.
        schedule: The time schedule for the assignment coefficient.
        solver: `"ab2"` for exponential Adams-Bashforth or `"euler"` for exponential Euler.

    Returns:
        Sampled residue classes, with shape :math:`(B, L)`.
    """
    if samples < 1:
        raise ValueError("samples must be a positive integer")

    L, _, _ = backbone.shape
    if context_coords is None:
        A = 0
    else:
        A, _ = context_coords.shape

    if seed is not None:
        torch.manual_seed(seed)

    if entity is None:
        entity = torch.zeros_like(index)

    backbone = backbone[None].to(device)
    index = index[None].to(device)
    entity = entity[None].to(device)

    if A == 0:
        context_coords = context_elements = None
    else:
        context_coords = context_coords[None].to(device)
        context_elements = context_elements[None].to(device)

    if max_edges is None:
        batch_size = samples
    else:
        E = (L + A) * (model.pair_max_neighbors + model.context_max_neighbors)
        if max_edges < samples * E:
            info = model.graph(backbone, context_coords=context_coords)
            E = info.edges.shape[1]
            if model.decoder_keep_context:
                E += info.context_edges.shape[1]

        batch_size = min(max(1, max_edges // E), samples)

    if coord_noise > 0.0:
        backbone = backbone + coord_noise * torch.randn(
            (samples, L, 4, 3), device=device
        )

    noise = torch.distributions.Dirichlet(
        torch.full(
            (samples, L, model.num_classes),
            start_temperature**-2,
            device=device,
        )
    ).sample()

    batches = []

    for i in range(0, samples, batch_size):
        noise_i = noise[i : i + batch_size]

        if coord_noise > 0.0:
            backbone_i = backbone[i : i + batch_size]
            index_i = index.expand(len(noise_i), -1)
            entity_i = entity.expand(len(noise_i), -1)
            if context_coords is None:
                context_i, elements_i = None, None
            else:
                context_i = context_coords.expand(len(noise_i), -1, -1)
                elements_i = context_elements.expand(len(noise_i), -1)
        else:
            backbone_i, index_i, entity_i = backbone, index, entity
            context_i, elements_i = context_coords, context_elements

        if classes_masked is None:
            classes_masked_i = None
        else:
            classes_masked_i = classes_masked.to(device).expand(len(backbone_i), -1)

        with torch.autocast(
            device_type=device,
            dtype=DTYPES.get(autocast),
            enabled=bool(autocast),
            cache_enabled=True,
        ):
            classes = sample_assignment_flow(
                model,
                backbone=backbone_i,
                index=index_i,
                entity=entity_i,
                classes_masked=classes_masked_i,
                context_coords=context_i,
                context_elements=elements_i,
                samples=len(noise_i) // len(backbone_i),
                temperature=temperature,
                steps=steps,
                x_start=noise_i,
                amino_acids_only=amino_acids_only,
                schedule=schedule,
                solver=solver,
            )

        batches.append(classes)

    return torch.cat(batches)


@torch.no_grad()
def score_sequences(  # noqa: PLR0913
    model: InverseFlow,
    backbone: Tensor,
    index: Tensor,
    classes: Tensor,
    entity: Tensor | None = None,
    context_coords: Tensor | None = None,
    context_elements: Tensor | None = None,
    device: Literal["cuda", "cpu"] = "cuda",
    autocast: Literal["float16", "bfloat16"] | None = None,
    seed: int | None = None,
    *,
    score: Literal["sum_log_prob", "mean_prob"] = "sum_log_prob",
) -> Tensor:
    r"""Score candidate sequences using the model's backbone-conditioned posterior.

    At :math:`t = \alpha = 0`, the base state :math:`x_0` is independent of the
    candidate sequence. A single denoising pass on that state provides the
    per-residue posterior marginals used to score all candidates against the
    given backbone and molecular context.

    Arguments:
        model: The InverseFlow denoising classifier.
        backbone: N, CA, C, and O coordinates, with shape :math:`(L, 4, 3)`.
        index: Residue indices, with shape :math:`(L)`.
        classes: Candidate residue classes, with shape :math:`(B, L)`.
        entity: Optional chain index of each residue, with shape :math:`(L)`. `None`
            treats all residues as a single chain.
        context_coords: Optional non-protein context atom coordinates, with shape
            :math:`(A, 3)`.
        context_elements: Optional atomic numbers of the context atoms, with shape
            :math:`(A)`. Required when `context_coords` is given.
        device: Inference device.
        autocast: Optional autocast dtype.
        seed: Optional seed for the shared Dirichlet base state.
        score: Sum candidate residue log probabilities with `sum_log_prob`, or
            average candidate residue probabilities with `mean_prob`.

    Returns:
        One score per candidate, with shape :math:`(B)`.
    """
    B, L = classes.shape

    origin = model
    if isinstance(origin, DistributedDataParallel):
        origin = origin.module
    num_classes = origin.num_classes

    if seed is not None:
        torch.manual_seed(seed)

    if entity is None:
        entity = torch.zeros_like(index)

    if context_coords is not None and context_coords.numel() == 0:
        context_coords = context_elements = None
    elif context_coords is not None:
        context_coords = context_coords[None].to(device)
        context_elements = context_elements[None].to(device)

    backbone = backbone[None].to(device)
    index = index[None].to(device)
    entity = entity[None].to(device)
    classes = classes.to(device)

    with torch.autocast(
        device_type=device,
        dtype=DTYPES.get(autocast),
        enabled=bool(autocast),
        cache_enabled=True,
    ):
        info = origin.graph(backbone, context_coords=context_coords)
        x_0 = torch.distributions.Dirichlet(
            torch.ones(1, L, num_classes, device=device)
        ).sample()
        logits = model(
            x_0,
            torch.zeros(1, device=device),
            backbone=backbone,
            index=index,
            entity=entity,
            info=info,
            context_coords=context_coords,
            context_elements=context_elements,
        )

    log_probs = F.log_softmax(logits.float(), dim=-1).expand(B, -1, -1)
    candidate_log_probs = log_probs.gather(-1, classes.unsqueeze(-1)).squeeze(-1)

    if score == "sum_log_prob":
        return candidate_log_probs.sum(dim=-1)
    elif score == "mean_prob":
        return candidate_log_probs.exp().mean(dim=-1)
    else:
        raise NotImplementedError(f"Unknown score {score!r}")


def ifold_run(args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915
    """Inverse-fold the protein assemblies of PDB/mmCIF inputs and write a FASTA file.

    All chains of an assembly are sampled jointly, conditioned on its non-protein
    context atoms. Each assembly is written as a single record whose chains are
    separated by `:`. A chain sequence spans its observed residue indices, with `-`
    at residues that are missing or have incomplete backbones, which are not sampled.

    The assemblies are parsed first, and their unresolved residues dropped. With
    `--compile auto`, the number of remaining residues decides whether the decoder is
    compiled, according to :func:`worth_compiling`.

    With `--fixed-residues`, a JSON file mapping structure paths to space-separated
    residue keys, such as `{"x.pdb": "A15 A16 B20"}`, the keyed residues keep their
    classes from the structure. Keys use mmCIF label chain IDs and sequence positions.
    `--key-source author` selects author chain IDs and residue numbers instead,
    including insertion codes. For PDB files, both use the chain IDs and residue
    numbers of the file, whose insertion codes are not supported.
    """
    fixed_residues = {}
    if args.fixed_residues is not None:
        fixed_residues = {
            Path(path).resolve(): keys.split()
            for path, keys in json.loads(args.fixed_residues.read_text()).items()
        }

    logger.info("Parsing %d assemblies", len(args.structures))

    assemblies = []
    for filename in tqdm(args.structures, ncols=88, ascii=True):
        target = load_structure(filename, key_source=args.key_source)

        if not target:
            logger.warning("Skipping %s: failed parsing", filename)
            continue

        resolved = np.isfinite(target["coords"][:, :4]).all(axis=(-1, -2))

        if not np.any(resolved):
            logger.warning("Skipping %s: no resolved protein backbone", filename)
            continue

        target = {
            **target,
            "coords": target["coords"][resolved, :4],
            "indices": target["indices"][resolved],
            "entities": target["entities"][resolved],
            "classes": target["classes"][resolved],
            "residue_keys": target["residue_keys"][resolved],
            "lengths": {
                e: target["indices"][target["entities"] == e].max() + 1
                for e in np.unique(target["entities"])
            },
        }
        target["classes_masked"] = get_fixed_classes(filename, target, fixed_residues)

        assemblies.append((filename, target))

    if not assemblies:
        raise ValueError("No input structures have a resolved protein backbone")

    tot_residues = sum(len(target["indices"]) for _, target in assemblies)

    if args.compile == "auto":
        compile = worth_compiling(tot_residues, args.samples, args.steps)
    else:
        compile = args.compile == "always"

    model = load_inverse_flow(args.model, device=args.device, compile=compile)

    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)

    fasta = FastaFile()
    for filename, target in tqdm(assemblies, desc="Sampling", ncols=88, ascii=True):
        classes = ifold_infer(
            model,
            backbone=torch.as_tensor(target["coords"]),
            index=torch.as_tensor(target["indices"]),
            entity=torch.as_tensor(target["entities"]),
            classes_masked=target["classes_masked"],
            context_coords=torch.as_tensor(target["context_coords"]),
            context_elements=torch.as_tensor(target["context_elements"]),
            max_edges=args.max_edges,
            samples=args.samples,
            temperature=args.temperature,
            start_temperature=args.start_temperature,
            steps=args.steps,
            coord_noise=args.coord_noise,
            device=args.device,
            autocast=args.autocast,
            seed=args.seed,
            amino_acids_only=args.amino_acids_only,
            schedule=args.schedule,
            solver=args.solver,
        )

        logger.info("Sampled %d sequences for %s", args.samples, filename.stem)

        for i, sample_classes in enumerate(classes.cpu().tolist()):
            chains = {
                entity: ["-"] * length for entity, length in target["lengths"].items()
            }
            for entity, index, cls in zip(
                target["entities"].tolist(),
                target["indices"].tolist(),
                sample_classes,
                strict=True,
            ):
                chains[entity][index] = AF3_FASTA[cls]

            slug = "_".join(filename.stem.split()) or "sequence"
            slug = f"{slug}_{i}" if args.samples > 1 else slug
            record_id, suffix = slug, 2
            while record_id in fasta:
                record_id, suffix = f"{slug}_{suffix}", suffix + 1
            fasta[record_id] = ":".join("".join(chain) for chain in chains.values())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fasta.write(args.output)

    logger.info("Wrote %d sequences to %s", len(fasta), args.output)


def get_fixed_classes(
    filename: Path, target: dict, fixed_residues: dict[Path, list[str]]
) -> Tensor | None:
    """Return the fixed classes of a target, or `None` without a selection.

    The target must hold resolved residues only, such that a key matching no residue
    has no resolved backbone.
    """
    keys = fixed_residues.get(filename.resolve())
    if not keys:
        return None

    keys = np.asarray(keys)

    # Whether each key matches each residue, with shape (N, L)
    matches = keys[:, None] == target["residue_keys"]
    counts = matches.sum(axis=1)
    missing = keys[counts == 0].tolist()
    ambiguous = keys[counts > 1].tolist()

    if missing:
        raise ValueError(f"{filename}: fixed residues {missing} have no resolved backbone")  # fmt: skip
    if ambiguous:
        raise ValueError(f"{filename}: fixed residues {ambiguous} are ambiguous")

    fixed = matches.any(axis=0)

    return torch.as_tensor(np.where(fixed, target["classes"], AF3_TOKEN_TO_CLS["MSK"]))


def encode_candidate_sequences(
    records: list[tuple[str, str]],
    indices: Tensor,
    entities: Tensor,
    scored: Tensor,
) -> Tensor:
    """Encode colon-separated candidate FASTA records at the scored positions.

    Return AF3 class IDs with one row per candidate and one column per scored
    position. Chains must match the assembly layout, and scored positions must
    contain a residue.
    """
    entity_ids = torch.unique(entities).tolist()
    lengths = [
        indices[entities == entity_id].max().item() + 1 for entity_id in entity_ids
    ]

    mismatched = [
        header
        for header, sequence in records
        if [len(chain) for chain in sequence.split(":")] != lengths
    ]
    if mismatched:
        raise ValueError(
            f"FASTA records {mismatched} don't match the chain lengths {lengths}"
        )

    classes = []
    for header, sequence in records:
        chains = dict(zip(entity_ids, sequence.split(":"), strict=True))
        residues = [
            chains[entity_id][res_id]
            for entity_id, res_id in zip(
                entities[scored].tolist(), indices[scored].tolist(), strict=True
            )
        ]
        if "-" in residues:
            raise ValueError(
                f"FASTA record '{header}' has gaps ('-') at scored positions"
            )
        classes.append(torch.from_numpy(seqres_to_classes("".join(residues))))

    return torch.stack(classes)


def iscore_run(args: argparse.Namespace) -> list[dict[str, str | float]]:
    """Score every FASTA sequence against a protein assembly and write a CSV file.

    Records follow the layout written by `inverseflow ifold`: one sequence per chain of the
    assembly, separated by `:`, each spanning its observed residue indices. Only
    residues with a resolved backbone are scored. Recovery is the expected fraction
    of matches when sampling from the model's per-residue posterior. Gaps (`-`) are
    allowed at unscored positions.
    """
    structure = args.structure
    records = list(FastaFile.read(args.fasta).items())

    target = load_structure(structure)

    if not target:
        raise ValueError(f"Failed parsing {structure}")

    backbone = torch.as_tensor(target["coords"][:, :4])
    indices = torch.as_tensor(target["indices"])
    entities = torch.as_tensor(target["entities"])

    resolved = torch.isfinite(backbone).all(dim=(-1, -2))

    if not torch.any(resolved):
        raise ValueError(f"No resolved protein backbone in {structure}")

    candidates = encode_candidate_sequences(records, indices, entities, resolved)
    model = load_inverse_flow(args.model, device=args.device, compile=args.compile)
    scores = score_sequences(
        model,
        backbone=backbone[resolved],
        index=indices[resolved],
        classes=candidates,
        entity=entities[resolved],
        context_coords=torch.as_tensor(target["context_coords"]),
        context_elements=torch.as_tensor(target["context_elements"]),
        device=args.device,
        autocast=args.autocast,
        seed=args.seed,
        score=args.score,
    )

    rows: list[dict[str, str | float]] = [
        {
            "backbone": structure.stem,
            "sequence": header.split()[0],
            args.score: score.item(),
        }
        for (header, _), score in zip(records, scores.cpu(), strict=True)
    ]
    logger.info("Scored %d sequences against %s", len(records), structure.stem)

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("backbone", "sequence", args.score))
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Wrote %d %s scores to %s", len(rows), args.score, output)
    return rows


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def ifold_parser() -> argparse.ArgumentParser:
    """Create the `inverseflow ifold` argument sub-parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "structures", type=Path, nargs="+", help="Input PDB/mmCIF structures"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("inverseflow-ifold.fasta"),
        help="Output FASTA",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        default=argparse.SUPPRESS,
        help="Model directory with config.yaml and state.pth",
    )
    parser.add_argument(
        "--samples", type=positive_int, default=1, help="Designs per structure"
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=2**22,
        help="Target number of graph edges per decoding batch. "
        "A single sample may exceed this budget.",
    )
    parser.add_argument(
        "--steps", type=positive_int, default=32, help="Number of integration steps"
    )
    parser.add_argument(
        "--schedule",
        choices=("prob_linear", "prob_square", "entropy_linear"),
        default="prob_square",
        help="Time schedule for the assignment coefficient",
    )
    parser.add_argument(
        "--solver",
        choices=("euler", "ab2"),
        default="ab2",
        help="Exponential Adams-Bashforth (ab2) or exponential Euler (euler)",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Optional posterior temperature"
    )
    parser.add_argument(
        "--start-temperature",
        type=float,
        default=1.0,
        help="Temperature of the initial Dirichlet noise, drawn from Dir(1 / T^2)",
    )
    parser.add_argument(
        "--coord-noise",
        type=float,
        default=0.0,
        help="Standard deviation, in angstrom, of the Gaussian noise added to each "
        "sample's backbone",
    )
    parser.add_argument(
        "--amino-acids-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Restrict sampled positions to the 20 standard amino acids. "
        "Use --no-amino-acids-only to allow any model residue class.",
    )
    parser.add_argument(
        "--key-source",
        choices=("author", "label"),
        default="label",
        help="Fixed-residue key source: label chain and sequence position, "
        "or author chain, number and insertion code",
    )
    parser.add_argument(
        "--fixed-residues",
        type=Path,
        help="JSON file mapping structure paths to space-separated residue keys to keep "
        'as in the structure, such as {"x.cif": "A15 A16 B20"}',
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic PyTorch algorithms and cuBLAS operations for "
        "reproducible runs with the same seed; may reduce performance",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="Compute device"
    )
    parser.add_argument(
        "--autocast", choices=("float16", "bfloat16"), help="Mixed-precision dtype"
    )
    parser.add_argument(
        "--compile",
        nargs="?",
        const="always",
        default="never",
        choices=("never", "always", "auto"),
        help="Compile the decoder, which pays off for many or large assemblies: "
        "`auto` compiles when the residues to sample, times samples and steps, "
        "predict it is worth it, and a bare `--compile` always compiles",
    )
    parser.set_defaults(run=ifold_run)
    return parser


def iscore_parser() -> argparse.ArgumentParser:
    """Create the `inverseflow iscore` argument sub-parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("structure", type=Path, help="Input PDB/mmCIF structure")
    parser.add_argument("fasta", type=Path, help="Candidate sequences to score")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("inverseflow-iscore.csv"),
        help="Output CSV of per-sequence scores",
    )
    parser.add_argument(
        "--score",
        choices=("sum_log_prob", "mean_prob"),
        default="sum_log_prob",
        help="Sum candidate residue log probabilities (sum_log_prob) or average "
        "candidate residue probabilities (mean_prob)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        default=argparse.SUPPRESS,
        help="Model directory with config.yaml and state.pth",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="Compute device"
    )
    parser.add_argument(
        "--autocast", choices=("float16", "bfloat16"), help="Mixed-precision dtype"
    )
    parser.add_argument("--compile", action="store_true", help="Compile the decoder")
    parser.set_defaults(run=iscore_run)
    return parser
