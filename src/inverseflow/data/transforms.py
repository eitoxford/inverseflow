# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Data transformations based on Biotite atom arrays."""

from typing import TypedDict

import biotite.structure as struct
import numpy as np
import torch
from biotite.structure import AtomArray
from rdkit.Chem import GetPeriodicTable
from torch import Tensor

from protein.constants import AA_1TO3, AA_3TO1_EXTENDED, AA_HEAVY_ATOMS
from protein.io import Metadata
from protein.structure import (
    get_residue_names,
    group_residues,
    sanitize_array,
)
from protein.utils import same_as_previous

# AF3 vocabulary
AF3_TOKENS = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK", "A", "C", "G", "U", "N", "DA", "DC", "DG", "DT", "DN", "MSK"]  # fmt: skip
AF3_TOKEN_TO_CLS = {token: i for i, token in enumerate(AF3_TOKENS)}
AF3_FASTA = [AA_3TO1_EXTENDED.get(token, "X") for token in AF3_TOKENS]

# Periodic table
PERIODIC_TABLE = GetPeriodicTable()
ELEMENTS = np.array([PERIODIC_TABLE.GetElementSymbol(i).upper() for i in range(1, 119)])  # fmt: skip


class IFoldTarget(TypedDict):
    """Inverse-folding target spanning one or more chains.

    Attributes:
        indices: Zero-based residue IDs with shape :math:`(L)`.
        coords: Atom-slot coordinates with NaNs for missing atoms.
        entities: Chain index of each residue, with shape :math:`(L)`.
        context_coords: Non-protein heavy-atom coordinates, with shape :math:`(A, 3)`.
        context_elements: Atomic numbers of the context atoms, with shape :math:`(A)`.
        chain_ids: (label, author) chain IDs, indexed by entity.
        classes: AF3 residue class indices with shape :math:`(L)`.
    """

    indices: np.ndarray | Tensor
    coords: np.ndarray | Tensor
    entities: np.ndarray | Tensor
    context_coords: np.ndarray | Tensor
    context_elements: np.ndarray | Tensor
    chain_ids: list[tuple[str, str]]
    classes: np.ndarray | Tensor


# Keep the established padding order for each residue in 16-slot coordinates.
_BACKBONE_PADDING = {
    "ALA": ("N", "CA", "N", "N", "CA", "CA", "N", "CA", "N", "O", "O"),
    "CYS": ("N", "O", "CA", "CA", "CA", "N", "CA", "O", "N", "N"),
    "ASP": ("O", "N", "C", "O", "N", "CA", "N", "O"),
    "GLU": ("O", "N", "N", "CA", "C", "CA", "N"),
    "PHE": ("C", "N", "CA", "C", "C"),
    "GLY": ("N", "CA", "N", "O", "C", "O", "C", "N", "CA", "CA", "C", "C"),
    "HIS": ("C", "C", "O", "C", "O", "O"),
    "ILE": ("C", "CA", "CA", "C", "N", "O", "O", "C"),
    "LYS": ("CA", "C", "N", "C", "CA", "CA", "C"),
    "LEU": ("CA", "O", "N", "O", "O", "N", "C", "C"),
    "MET": ("C", "N", "O", "N", "O", "CA", "O", "CA"),
    "ASN": ("O", "O", "C", "N", "C", "C", "C", "C"),
    "PRO": ("O", "CA", "C", "C", "N", "C", "N", "CA", "N"),
    "GLN": ("CA", "CA", "C", "C", "O", "CA", "CA"),
    "ARG": ("CA", "O", "O", "C", "C"),
    "SER": ("CA", "C", "C", "O", "N", "N", "CA", "C", "C", "N"),
    "THR": ("O", "C", "N", "N", "C", "CA", "CA", "O", "N"),
    "VAL": ("CA", "O", "N", "N", "O", "CA", "C", "N", "O"),
    "TRP": ("C", "N"),
    "TYR": ("O", "CA", "CA", "CA"),
    "UNK": ("O", "C", "O", "N", "O", "N", "O", "C", "N", "C", "CA", "C"),
}  # fmt: skip
ATOM_SLOT_RESIDUE_NAMES = np.array(list(AA_HEAVY_ATOMS))
RESIDUE_ATOM_SLOTS = np.array(
    [atoms + _BACKBONE_PADDING[residue] for residue, atoms in AA_HEAVY_ATOMS.items()]
)


def filter_protein(model: AtomArray, metadata: Metadata | None = None) -> np.ndarray:
    """Filter for amino-acid atoms that belong to protein chains.

    Protein chains are those of polypeptide entities, such that free amino-acid
    ligands are excluded. Without molecule types, as for PDB files, they are the
    chains with a SEQRES record. PDB ligands share chain IDs with polymers, so only
    ligands on chains without SEQRES are excluded. Without either, or without
    metadata, every amino acid is kept.

    Arguments:
        model: Atom array whose chain IDs match those of `metadata`.
        metadata: Entry metadata, with molecule types for mmCIF files and SEQRES
            records, or `None`.

    Returns:
        A boolean mask with shape :math:`(N)`.
    """
    mask = struct.filter_amino_acids(model)

    if metadata is None:
        return mask
    elif metadata.types:
        mask &= np.isin(
            model.chain_id,
            [chain_id for chain_id, typ in metadata.types.items() if typ == "PP"],
        )
    elif metadata.seqres:
        mask &= np.isin(model.chain_id, list(metadata.seqres))

    return mask


def model_to_atom_slots(
    model: AtomArray,
    starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map model residues and their coordinates into 16 atom slots.

    MSE is converted to MET, with SE coordinates assigned to SD. Unsupported
    residue names map to UNK. Each atom fills every slot bearing its name, such that ghost
    slots repeat backbone coordinates.

    Arguments:
        model: Atoms with contiguous residues and unique atom names per residue, as
            returned by `group_residues` after `sanitize_array`. Otherwise, the last
            atom of a duplicated name fills its slots.
        starts: Start index of each residue, with shape :math:`(L)`.

    Returns:
        The entity IDs, i.e. the index of each residue's chain in chain-ID order,
        residue IDs, and mapped residue names, with shape :math:`(L)`, and
        atom-slot coordinates with shape :math:`(L, 16, 3)`, with NaNs for missing atoms.

    Raises:
        ValueError: Several residues of a chain share a residue ID.
    """
    _, entity_ids = np.unique(model.chain_id[starts], return_inverse=True)
    res_ids = model.res_id[starts]

    duplicates = np.sum(same_as_previous(entity_ids) & same_as_previous(res_ids))
    if duplicates > 0:
        raise ValueError(f"found {duplicates} duplicate sequence IDs")

    res_names = get_residue_names(model, starts)
    res_names[res_names == "MSE"] = "MET"
    res_names[~np.isin(res_names, ATOM_SLOT_RESIDUE_NAMES)] = "UNK"

    atom_names = model.atom_name.copy()
    atom_names[(model.res_name == "MSE") & (atom_names == "SE")] = "SD"

    lengths = np.diff(starts, append=len(model))
    inverse = np.repeat(np.arange(len(starts)), lengths)

    # Scatter atoms into their slots
    rows = np.argmax(ATOM_SLOT_RESIDUE_NAMES == res_names[:, None], axis=-1)
    slots = RESIDUE_ATOM_SLOTS[rows]
    i, j = np.nonzero(slots[inverse] == atom_names[:, None])
    coords = np.full((*slots.shape, 3), np.nan, dtype=np.float32)
    coords[inverse[i], j] = model.coord[i]

    return entity_ids.astype(np.int64), res_ids, res_names, coords


def model_to_ifold_target(
    model: AtomArray,
    metadata: Metadata | None = None,
    as_array: bool = False,
) -> IFoldTarget:
    """Build a 16-slot inverse-folding target with its non-protein context.

    Protein chains are selected by `filter_protein`, such that free amino-acid ligands
    are part of the context. The protein and the context are sanitized separately.
    Non-protein context includes nucleic acids and ligands, but excludes solvent and
    hydrogen, matching LigandMPNN's heavy-atom context. Sanitization warnings are
    emitted, not captured.

    Unresolved residues absent from the atom array are omitted. Rows
    are sorted by chain ID, then residue ID, while `indices` retain the original,
    zero-based residue IDs and `entities` the index of each residue's chain, in
    chain-ID order. Missing atoms within an observed residue remain NaN.

    Observed MSE is converted to MET, with SE coordinates assigned to SD, without
    modifying the input model. Other unsupported residue names map to UNK.

    Arguments:
        model: Atom array of one model of one or more chains, such as an assembly
            returned by `load_assembly`.
        metadata: Entry metadata, with molecule types for mmCIF files and SEQRES
            records. Without metadata, every amino acid is protein and author chain
            IDs are label chain IDs.
        as_array: Return NumPy arrays instead of PyTorch tensors for numeric fields.

    Returns:
        A dictionary with observed-residue `entities`, `indices`, and `classes` with
        shape :math:`(L)`, `coords` with shape :math:`(L, 16, 3)`, concatenated across
        chains, `context_coords` with shape :math:`(A, 3)`, `context_elements` with
        shape :math:`(A)`, and a `chain_ids` list of (label, author) chain IDs, indexed
        by entity. L is the number of observed amino-acid residues and A the number of
        non-protein heavy atoms.

    Raises:
        ValueError: No protein atom is left after sanitization, or a chain has
            duplicate sequence IDs.
    """
    model = model[~struct.filter_solvent(model)]

    is_protein = filter_protein(model, metadata)
    protein = sanitize_array(model[is_protein])
    auth_ids = {} if metadata is None else metadata.auth_ids

    if len(protein) == 0:
        raise ValueError("model is empty")

    protein, starts = group_residues(protein)
    entities, res_ids, res_names, coords = model_to_atom_slots(protein, starts)

    res_classes = [
        AF3_TOKEN_TO_CLS.get(res_name, AF3_TOKEN_TO_CLS["UNK"])
        for res_name in res_names
    ]

    # Non-protein context
    context = sanitize_array(model[~is_protein])

    elements = np.char.upper(np.char.strip(context.element))
    matches = elements[:, None] == ELEMENTS
    elements = np.where(
        np.any(matches, axis=-1),
        np.argmax(matches, axis=-1) + 1,
        0,
    )

    keep = elements > 1  # heavy atoms

    target = {
        "entities": entities,
        "indices": np.asarray(res_ids, dtype=np.int64) - 1,
        "classes": np.asarray(res_classes, dtype=np.int64),
        "coords": coords,
        "context_coords": context.coord[keep].astype(np.float32),
        "context_elements": elements[keep],
    }

    if not as_array:
        target = {key: torch.as_tensor(value) for key, value in target.items()}

    target["chain_ids"] = [
        (chain_id, auth_ids.get(chain_id, chain_id))
        for chain_id in np.unique(protein.chain_id).tolist()
    ]

    return target


def seqres_to_classes(seqres: str | list[str]) -> np.ndarray:
    """Map a sequence to AF3 residue classes.

    Arguments:
        seqres: One-letter sequence string or list of three-letter residue names.
            Codes are uppercased and MSE maps to MET. Unknown codes become UNK.

    Returns:
        Residue class indices, with shape :math:`(L)`.
    """
    if isinstance(seqres, str):
        res_names = [AA_1TO3.get(letter.upper(), "UNK") for letter in seqres]
    else:
        res_names = [res_name.strip().upper() for res_name in seqres]

    res_names = ["MET" if res_name == "MSE" else res_name for res_name in res_names]

    return np.asarray(
        [
            AF3_TOKEN_TO_CLS.get(res_name, AF3_TOKEN_TO_CLS["UNK"])
            for res_name in res_names
        ],
        dtype=np.int64,
    )
