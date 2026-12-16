# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Permissive PDB and mmCIF I/O based on Biotite."""

import io
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, overload

import biotite.structure as struct
import numpy as np
from biotite.structure import AtomArray, AtomArrayStack
from biotite.structure.io import pdbx
from biotite.structure.io.pdb import PDBFile
from biotite.structure.io.pdbx import CIFCategory, CIFFile
from biotite.structure.io.pdbx import get_structure as get_pdbx_structure
from biotite.structure.io.pdbx import set_structure as set_pdbx_structure
from biotite.structure.io.pdbx.convert import _parse_operation_expression

from protein.constants import AA_1TO3
from protein.structure import resolve_seqres
from protein.utils import run_zip


@dataclass(kw_only=True)
class Metadata:
    """Entry-level provenance read from a structure file's header.

    Attributes:
        methods: Experimental methods, upper-cased, e.g. `{"X-RAY DIFFRACTION"}`.
            Empty when the file carries no method record.
        resolution: Best reported resolution in ångströms, or `None` when the entry
            reports none, as for NMR.
        seqres: Mapping from chain IDs to deposited three-letter residue-code lists.
            Microheterogeneous positions list every possible code, joined by `|`, as
            in `"MSE|MET"`. Empty when the file carries no sequence records.
        auth_ids: Mapping from label chain IDs, as used by `seqres`, to author
            chain IDs. Empty for PDB files, whose chain IDs are already author IDs,
            and for mmCIF files carrying no `_atom_site.auth_asym_id` column.
        types: Mapping from label chain IDs to molecule type. Empty for PDB files.
    """

    methods: set[str]
    resolution: float | None
    seqres: dict[str, list[str]] = field(default_factory=dict)
    auth_ids: dict[str, str] = field(default_factory=dict)
    types: dict[str, Literal["PP", "DNA", "RNA", "OTHER"]] = field(default_factory=dict)


def resolve_format(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None,
) -> Literal["mmcif", "pdb"]:
    """Return the requested structure format or infer it from the suffix.

    Arguments:
        filename: File path whose final suffix is used for format inference.
        fmt: Explicit format override. If `None`, a suffix containing "cif"
            (case-insensitive) selects mmCIF; all other suffixes select PDB.
    """
    if fmt:
        return fmt
    elif "cif" in Path(filename).suffix.lower():
        return "mmcif"
    else:
        return "pdb"


@overload
def loads_array(
    text: str,
    fmt: Literal["mmcif", "pdb"],
    model: int,
    return_metadata: Literal[False],
) -> AtomArray: ...


@overload
def loads_array(
    text: str,
    fmt: Literal["mmcif", "pdb"],
    model: int,
    return_metadata: Literal[True],
) -> tuple[AtomArray, Metadata]: ...


@overload
def loads_array(
    text: str,
    fmt: Literal["mmcif", "pdb"],
    model: None,
    return_metadata: Literal[False],
) -> AtomArrayStack: ...


@overload
def loads_array(
    text: str,
    fmt: Literal["mmcif", "pdb"],
    model: None,
    return_metadata: Literal[True],
) -> tuple[AtomArrayStack, Metadata]: ...


def loads_array(
    text: str,
    fmt: Literal["mmcif", "pdb"] = "pdb",
    model: int | None = 0,
    return_metadata: bool = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray | AtomArrayStack | tuple[AtomArray | AtomArrayStack, Metadata]:
    """Load one or all atom arrays from an in-memory PDB or mmCIF string.

    For mmCIF, label chain and sequence IDs are stored in `chain_id` and `res_id`. See
    :func:`load_array` for a caveat about alternate locations.

    Arguments:
        text: Complete PDB or mmCIF file contents.
        fmt: File format of `text`.
        model: Zero-based model index, or `None` to load every model as a stack.
        return_metadata: Return a tuple of the array and the entry's metadata,
            including the SEQRES record, instead of just the array. Its
            microheterogeneous positions are resolved against the array, as by
            :func:`protein.structure.resolve_seqres`.
        kwargs: Additional Biotite reader options, such as `extra_fields` to
            keep annotations, `altloc` to resolve alternative locations, or
            `include_bonds` to attach bonds to the array. The `occupancy` annotation
            is always requested. For mmCIF, `use_author_fields` is fixed to `False`
            and must not be supplied here.
    """
    handle = io.StringIO(text)
    model = None if model is None else model + 1

    kwargs.setdefault("altloc", "first")
    kwargs["extra_fields"] = [*kwargs.get("extra_fields", []), "occupancy"]

    if fmt == "pdb":
        array = PDBFile.read(handle).get_structure(model=model, **kwargs)
        metadata = loads_metadata(text, fmt=fmt) if return_metadata else None
    elif fmt == "mmcif":
        cif = CIFFile.read(handle)
        array = get_pdbx_structure(
            cif,
            model=model,
            use_author_fields=False,
            **kwargs,
        )
        metadata = mmcif_metadata(cif) if return_metadata else None
    else:
        raise NotImplementedError(f"Unknown file format '{fmt}'.")

    if return_metadata:
        metadata.seqres = resolve_seqres(metadata.seqres, array)
        return array, metadata
    else:
        return array


@overload
def load_array(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None,
    model: int,
    return_metadata: Literal[False],
) -> AtomArray: ...


@overload
def load_array(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None,
    model: int,
    return_metadata: Literal[True],
) -> tuple[AtomArray, Metadata]: ...


@overload
def load_array(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None,
    model: None,
    return_metadata: Literal[False],
) -> AtomArrayStack: ...


@overload
def load_array(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None,
    model: None,
    return_metadata: Literal[True],
) -> tuple[AtomArrayStack, Metadata]: ...


def load_array(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
    model: int | None = 0,
    return_metadata: bool = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray | AtomArrayStack | tuple[AtomArray | AtomArrayStack, Metadata]:
    """Load one or all atom arrays from a PDB or mmCIF file.

    Warning:
        With `altloc="first"` (the default) or `altloc="occupancy"`, Biotite resolves
        alternate locations for each residue independently, such that conformers
        correlated across residues may be mixed. In practice, this is rare, as
        depositors usually label correlated conformers with the same altloc ID and
        list them in the same order. Correlated conformers cannot be resolved in a
        principled way without the `_atom_sites_alt_ens` and `_atom_sites_alt_gen`
        ensemble categories, which are absent from PDB entries.

    Arguments:
        filename: Path to the structure file to read.
        fmt: File format override, or `None` to infer the format from the filename suffix.
        model: Zero-based model index, or `None` to load every model as a stack.
        return_metadata: Return a tuple of the array and the entry's metadata,
            including the SEQRES record, instead of just the array.
        kwargs: Additional Biotite reader options passed through `loads_array`.
    """
    return loads_array(
        Path(filename).read_text(),
        fmt=resolve_format(filename, fmt),
        model=model,
        return_metadata=return_metadata,
        **kwargs,
    )


def _complete_residue_bonds(array: AtomArray | AtomArrayStack) -> struct.BondList:
    """The array's bonds plus the component dictionary's within residues that have none."""
    bonds = array.bonds.as_array()
    ends = struct.get_residue_positions(array, bonds[:, :2].ravel()).reshape(-1, 2)
    bonded = ends[ends[:, 0] == ends[:, 1], 0]
    unbonded = ~np.isin(
        struct.get_residue_positions(array, np.arange(array.array_length())), bonded
    )
    if not unbonded.any():
        return array.bonds
    indices = np.flatnonzero(unbonded)
    added = struct.connect_via_residue_names(array[..., indices], inter_residue=False)
    added = added.as_array()
    added[:, :2] = indices[added[:, :2]]
    return struct.BondList(array.array_length(), np.concatenate([bonds, added]))


def dumps_array(
    array: AtomArray | AtomArrayStack,
    fmt: Literal["mmcif", "pdb"] = "pdb",
    seqres: dict[str, list[str]] | None = None,
    polymer_types: dict[str, str] | None = None,
) -> str:
    """Serialize an atom array or model stack and optional residue-code mapping.

    Missing occupancy and B-factor annotations default to 1 and 0 respectively
    for both formats. Existing values and the input array are preserved.

    In mmCIF, an array with bonds lists them in `chem_comp_bond` and `struct_conn`. A
    residue without intra-residue bonds is listed with Biotite's component dictionary
    bonds, as Biotite's reader takes a residue's bonds from `chem_comp_bond` alone
    when the file has one.

    Arguments:
        array: Atom array or model stack to serialize.
        fmt: Output file format.
        seqres: Optional mapping from chain IDs to ordered three-letter residue-code
            lists to write as sequence records. Codes joined by `|`, as in `"MSE|MET"`,
            are written as microheterogeneity in mmCIF, and as their first code in
            PDB. PDB chain IDs must be one character. In mmCIF, its chains are the
            `polymer` entities and every other chain a `non-polymer` one.
        polymer_types: mmCIF `_entity_poly.type` of `seqres` chains, such as
            `"polydeoxyribonucleotide"`; `"polypeptide(L)"` for a chain it does not
            name. Not written in PDB.

    Raises:
        ValueError: The array carries an `entity_id` annotation, a PDB chain ID does
            not contain exactly one character, or `polymer_types` names a chain
            `seqres` does not.
    """
    if set(polymer_types or {}) - set(seqres or {}):
        raise ValueError("Polymer types must name chains of `seqres`.")
    array = array.copy()
    for key, default in {"occupancy": 1.0, "b_factor": 0.0}.items():
        if not hasattr(array, key):
            array.set_annotation(key, np.full(array.array_length(), default))

    if fmt == "pdb":
        writer = PDBFile()
        writer.set_structure(array)

        records = []
        for chain_id, sequence in (seqres or {}).items():
            if len(chain_id) != 1:
                raise ValueError("PDB chain IDs must contain exactly one character.")
            chunks = [sequence[i : i + 13] for i in range(0, len(sequence), 13)]
            for serial, chunk in enumerate(chunks or [[]], start=1):
                records.append(
                    f"SEQRES {serial:>3} {chain_id} {len(sequence):>4}  "
                    + " ".join(monomer.upper().split("|")[0] for monomer in chunk)
                )
        records = "\n".join(records) + "\n"
    elif fmt == "mmcif":
        writer = CIFFile()

        # Biotite copies an `entity_id` annotation into `label_entity_id`, which would
        # let distinct label chains share a label entity. Entities are derived from
        # chain IDs instead.
        if hasattr(array, "entity_id"):
            raise ValueError(
                "Entity IDs are derived from chain IDs and must not be set."
            )

        if array.bonds is not None and array.bonds.get_bond_count() > 0:
            array.bonds = _complete_residue_bonds(array)
        set_pdbx_structure(writer, array)
        if "charge" in array.get_annotation_categories():
            # Biotite signs formal charges (`+1`); mmCIF types them as integers, and
            # OpenStructure's reader refuses the sign.
            charge = array.charge
            writer.block["atom_site"]["pdbx_formal_charge"] = pdbx.CIFColumn(
                pdbx.CIFData(charge.astype(str)),
                np.where(charge == 0, pdbx.MaskValue.MISSING, pdbx.MaskValue.PRESENT),
            )

        if seqres:
            chain_ids = [*array.chain_id.astype(str), *seqres]
            chain_ids = list(dict.fromkeys(chain_ids))
            entity_by_chain = {
                chain_id: str(index + 1) for index, chain_id in enumerate(chain_ids)
            }
            writer.block["entity"] = CIFCategory(
                {
                    "id": [entity_by_chain[chain_id] for chain_id in chain_ids],
                    "type": [
                        "polymer" if chain_id in seqres else "non-polymer"
                        for chain_id in chain_ids
                    ],
                }
            )
            writer.block["entity_poly"] = CIFCategory(
                {
                    "entity_id": [entity_by_chain[chain_id] for chain_id in seqres],
                    "type": [
                        (polymer_types or {}).get(chain_id, "polypeptide(L)")
                        for chain_id in seqres
                    ],
                    "pdbx_strand_id": list(seqres),
                }
            )
            rows = [
                (entity_by_chain[chain], res_id, monomer, "y" if "|" in code else "n")
                for chain, sequence in seqres.items()
                for res_id, code in enumerate(sequence, start=1)
                for monomer in code.split("|")
            ]
            entity_ids, nums, monomers, heteros = zip(*rows) if rows else ([],) * 4
            writer.block["entity_poly_seq"] = CIFCategory(
                {
                    "entity_id": list(entity_ids),
                    "num": list(nums),
                    "mon_id": list(monomers),
                    "hetero": list(heteros),
                }
            )
            writer.block["struct_asym"] = CIFCategory(
                {
                    "id": chain_ids,
                    "entity_id": [entity_by_chain[chain] for chain in chain_ids],
                }
            )
    else:
        raise NotImplementedError(f"Unknown file format '{fmt}'.")

    handle = io.StringIO()
    writer.write(handle)
    text = handle.getvalue()

    if fmt == "pdb" and seqres:
        text = records + text

    return text


def dump_array(
    array: AtomArray | AtomArrayStack,
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
    seqres: dict[str, list[str]] | None = None,
    polymer_types: dict[str, str] | None = None,
) -> None:
    """Write an atom array or model stack and optional residue-code mapping.

    Bonds are written as by :func:`dumps_array`.

    Arguments:
        array: Atom array or model stack to serialize.
        filename: Destination path. An existing file is overwritten.
        fmt: File format override, or `None` to infer the format from the filename suffix.
        seqres: Optional mapping from chain IDs to ordered three-letter residue-code
            lists to write as sequence records. Codes joined by `|`, as in `"MSE|MET"`,
            are written as microheterogeneity in mmCIF, and as their first code in
            PDB. PDB chain IDs must be one character.
        polymer_types: see :func:`dumps_array`.
    """
    filename = Path(filename)
    filename.write_text(
        dumps_array(
            array,
            fmt=resolve_format(filename, fmt),
            seqres=seqres,
            polymer_types=polymer_types,
        )
    )


def mmcif_seqres(cif: CIFFile) -> dict[str, list[str]]:
    """Extract deposited three-letter residue-code lists from an mmCIF file.

    The `_entity_poly_seq` table is preferred, as it retains microheterogeneity such
    as MSE and MET sharing a sequence number. The monomers sharing a number are joined
    by `|` in their deposited order, as in `"MSE|MET"`. See
    :func:`protein.structure.resolve_seqres` to resolve them against the
    residues of a loaded array.

    Each entity's sequence is resolved in this order:

    1. `_entity_poly_seq`, retaining its three-letter monomer codes.
    2. `pdbx_seq_one_letter_code`, retaining parenthesized modified monomers and
       expanding ordinary one-letter codes with `AA_1TO3`.
    3. `pdbx_seq_one_letter_code_can`, expanding its canonical one-letter codes with
       `AA_1TO3`.

    Entity sequences are mapped to label chain IDs, matching the `chain_id` annotation
    returned by `loads_array()`.

    Arguments:
        cif: Parsed mmCIF file with a single data block containing polymer sequence
            categories and, when available, entity-to-chain mappings.

    Warns:
        UserWarning: `_struct_asym` and `_atom_site` disagree about a chain's entity.
            The existing mapping from `_struct_asym` is retained.
    """
    block = cif.block
    sequences: dict[str, list[str]] = {}

    if "entity_poly" not in block:
        return sequences

    poly = block["entity_poly"]
    entity_ids = poly["entity_id"].as_array(str)
    entity_codes = (
        poly["pdbx_seq_one_letter_code"].as_array(str)
        if "pdbx_seq_one_letter_code" in poly
        else None
    )
    entity_codes_can = (
        poly["pdbx_seq_one_letter_code_can"].as_array(str)
        if "pdbx_seq_one_letter_code_can" in poly
        else None
    )

    # 1. Prefer `_entity_poly_seq`, joining the monomers sharing a position without
    #    translating their codes.
    if "entity_poly_seq" in block:
        monomers: dict[str, dict[str, list[str]]] = defaultdict(dict)
        poly_seq = block["entity_poly_seq"]
        for entity_id, pos, monomer in zip(
            poly_seq["entity_id"].as_array(str),
            poly_seq["num"].as_array(str),
            poly_seq["mon_id"].as_array(str),
            strict=True,
        ):
            options = monomers[entity_id].setdefault(pos, [])
            if monomer.upper() not in options:
                options.append(monomer.upper())

        sequences.update(
            {
                entity_id: ["|".join(options) for options in seq_dict.values()]
                for entity_id, seq_dict in monomers.items()
            }
        )

    for i, entity_id in enumerate(entity_ids):
        if entity_id in sequences:
            continue

        # 2. Prefer the non-canonical code, preserving `(XYZ)` modified monomers.
        code = entity_codes[i] if entity_codes is not None else "?"
        if code not in (".", "?"):
            sequences[entity_id] = [
                modified.upper() if modified else AA_1TO3.get(letter.upper(), "UNK")
                for modified, letter in re.findall(r"\(([^)]+)\)|([A-Za-z])", code)
            ]
            continue

        # 3. Fall back to the deposited canonical one-letter code.
        code = entity_codes_can[i] if entity_codes_can is not None else "?"
        if code not in (".", "?"):
            sequences[entity_id] = [
                AA_1TO3.get(letter.upper(), "UNK")
                for letter in code
                if not letter.isspace()
            ]

    return {
        chain_id: sequences[entity_id]
        for chain_id, entity_id in mmcif_entity_ids(cif).items()
        if entity_id in sequences
    }


def mmcif_entity_ids(cif: CIFFile) -> dict[str, str]:
    """Map each label chain ID to its entity ID.

    Arguments:
        cif: Parsed mmCIF file.
    """
    block = cif.block
    entity_ids: dict[str, str] = {}

    # Map entity sequences to label chain IDs from `_struct_asym`, which is the
    # canonical mapping between `_atom_site.label_asym_id` and entities.
    if "struct_asym" in block:
        entity_ids.update(
            zip(
                block["struct_asym"]["id"].as_array(str),
                block["struct_asym"]["entity_id"].as_array(str),
                strict=True,
            )
        )
    # Fall back to the equivalent mapping in `_atom_site` for incomplete files.
    if (
        "atom_site" in block
        and "label_asym_id" in block["atom_site"]
        and "label_entity_id" in block["atom_site"]
    ):
        for chain_id, entity_id in run_zip(
            block["atom_site"]["label_asym_id"].as_array(str),
            block["atom_site"]["label_entity_id"].as_array(str),
        ):
            prev_id = entity_ids.setdefault(chain_id, entity_id)
            if prev_id != entity_id:
                warnings.warn(
                    f"Conflicting entities for chain {chain_id}: "
                    f"{prev_id} in _struct_asym, {entity_id} in _atom_site.",
                    stacklevel=2,
                )

    return entity_ids


def mmcif_auth_ids(cif: CIFFile) -> dict[str, str]:
    """Map each label chain ID to its author chain ID.

    The mapping is read from the `_atom_site.label_asym_id` and
    `_atom_site.auth_asym_id` column pair. Chains whose author ID is unset, or absent
    from the file, are omitted. A label chain reporting several author IDs keeps the
    first and warns.

    Arguments:
        cif: Parsed mmCIF file.
    """
    block = cif.block
    auth_ids: dict[str, str] = {}

    if "atom_site" not in block:
        return auth_ids

    atom_site = block["atom_site"]

    if "label_asym_id" not in atom_site or "auth_asym_id" not in atom_site:
        return auth_ids

    for label_id, auth_id in run_zip(
        atom_site["label_asym_id"].as_array(str),
        atom_site["auth_asym_id"].as_array(str),
    ):
        if auth_id in (".", "?", ""):
            continue

        prev_id = auth_ids.setdefault(label_id, auth_id)
        if prev_id != auth_id:
            warnings.warn(
                f"Conflicting author IDs for chain {label_id}: {prev_id}, {auth_id}.",
                stacklevel=2,
            )

    return auth_ids


POLYMER_TYPES = {
    "polypeptide(L)": "PP",
    "polypeptide(D)": "PP",
    "polyribonucleotide": "RNA",
    "polydeoxyribonucleotide": "DNA",
}


def mmcif_polymer_types(
    cif: CIFFile,
) -> dict[str, Literal["PP", "DNA", "RNA", "OTHER"]]:
    """Map each label chain ID to its polymer type.

    The type is read from `_entity_poly.type` and mapped through
    :data:`POLYMER_TYPES`: L- and D-polypeptides become `"PP"`, polyribonucleotides
    `"RNA"` and polydeoxyribonucleotides `"DNA"`. Other polymer types, such as hybrids
    or polysaccharides, become `"OTHER"`. Non-polymer chains are omitted.

    Arguments:
        cif: Parsed mmCIF file.
    """
    block = cif.block
    types: dict[str, str] = {}

    if "entity_poly" not in block or "type" not in block["entity_poly"]:
        return types

    poly = block["entity_poly"]

    for entity_id, entity_type in zip(
        poly["entity_id"].as_array(str),
        poly["type"].as_array(str),
        strict=True,
    ):
        types[entity_id] = POLYMER_TYPES.get(entity_type, "OTHER")

    return {
        chain_id: types[entity_id]
        for chain_id, entity_id in mmcif_entity_ids(cif).items()
        if entity_id in types
    }


def mmcif_metadata(cif: CIFFile) -> Metadata:
    """Extract entry-level provenance from a parsed mmCIF file.

    Resolution is read from the category matching the experiment, preferring
    `_refine.ls_d_res_high`, then `_em_3d_reconstruction.resolution`, then
    `_reflns.d_resolution_high`. Missing or unparsable values become `None`.

    Arguments:
        cif: Parsed mmCIF file. Categories deserialized here, such as `_atom_site`,
            are cached by the file, such that sharing it with :func:`get_structure`
            avoids parsing them twice.
    """
    methods: set[str] = set()
    resolution: float | None = None

    block = cif.block

    if "exptl" in block and "method" in block["exptl"]:
        for method in block["exptl"]["method"].as_array(str):
            if method.strip() not in {"", ".", "?"}:
                methods.add(method.strip().upper())

    for category, key in (
        ("refine", "ls_d_res_high"),
        ("em_3d_reconstruction", "resolution"),
        ("reflns", "d_resolution_high"),
    ):
        if category in block and key in block[category]:
            for value in block[category][key].as_array(str):
                try:
                    resolution = float(value)
                except ValueError:
                    continue
                break
            else:
                continue
            break

    return Metadata(
        methods=methods,
        resolution=resolution,
        seqres=mmcif_seqres(cif),
        auth_ids=mmcif_auth_ids(cif),
        types=mmcif_polymer_types(cif),
    )


def loads_metadata(
    text: str,
    fmt: Literal["mmcif", "pdb"] = "pdb",
) -> Metadata:
    """Extract entry-level provenance from a PDB or mmCIF string.

    For mmCIF, see :func:`mmcif_metadata`. For PDB, the method is read from `EXPDTA`,
    the resolution from `REMARK 2`, and sequences from `SEQRES` records.

    Arguments:
        text: Complete PDB or mmCIF file contents.
        fmt: File format of `text`.
    """
    methods: set[str] = set()
    resolution: float | None = None
    seqres: dict[str, list[str]] = {}

    if fmt == "pdb":
        for line in text.splitlines():
            if line.startswith("EXPDTA"):
                methods = {
                    method.strip().upper()
                    for method in line[10:].split(";")
                    if method.strip()
                }
                break

        for line in text.splitlines():
            if line.startswith("REMARK   2 RESOLUTION."):
                match = re.search(r"(\d+\.?\d*)\s*ANGSTROM", line)
                if match:
                    resolution = float(match[1])
                    break

        for line in text.splitlines():
            if line.startswith("SEQRES"):
                seqres.setdefault(line[11], []).extend(
                    monomer.upper() for monomer in line[19:].split()
                )
    elif fmt == "mmcif":
        return mmcif_metadata(CIFFile.read(io.StringIO(text)))
    else:
        raise NotImplementedError(f"Unknown file format '{fmt}'.")

    return Metadata(methods=methods, resolution=resolution, seqres=seqres)


def load_metadata(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
) -> Metadata:
    """Extract entry-level provenance from a PDB or mmCIF file.

    Arguments:
        filename: Path to a PDB or mmCIF file.
        fmt: File format override, or `None` to infer the format from the filename suffix.
    """
    return loads_metadata(
        Path(filename).read_text(),
        fmt=resolve_format(filename, fmt),
    )


def mmcif_operations(expression: str) -> list[tuple[str, ...]]:
    """Parse a `_pdbx_struct_assembly_gen.oper_expression` into operation sequences.

    For example, "(1,2)(3)" returns [("3", "1"), ("3", "2")].

    Arguments:
        expression: Operation expression of comma-separated IDs and integer ranges.
    """
    return _parse_operation_expression(expression)


def mmcif_assembly(
    cif: CIFFile,
    assembly_id: str | None = None,
    **kwargs,  # noqa: ANN003
) -> AtomArray:
    """Build a biological assembly from a parsed mmCIF file.

    Equivalent to :func:`biotite.structure.io.pdbx.get_assembly`, including the order
    of atoms and the `sym_id` annotation, but scales to assemblies of thousands of
    copies, such as icosahedral capsids. Biotite orders the copies by `sym_id` with
    one mask over the whole assembly per copy, which is quadratic in the number of
    copies, whereas a single stable sort is used here.

    Arguments:
        cif: Parsed mmCIF file with `_pdbx_struct_assembly_gen` and
            `_pdbx_struct_oper_list` categories.
        assembly_id: Assembly identifier, or `None` for the first declared one.
        kwargs: Biotite reader options forwarded to
            :func:`biotite.structure.io.pdbx.get_structure`, whose `model` must select
            a single model.

    Raises:
        KeyError: The file declares no assembly `assembly_id`.
    """
    block = cif.block
    gen = block["pdbx_struct_assembly_gen"]
    oper = block["pdbx_struct_oper_list"]

    # Generator rows for the requested assembly
    gen_ids = gen["assembly_id"].as_array(str)
    gen_expressions = gen["oper_expression"].as_array(str)
    gen_asym_lists = gen["asym_id_list"].as_array(str)

    assembly_id = gen_ids[0] if assembly_id is None else assembly_id
    rows = np.flatnonzero(gen_ids == assembly_id)
    if not rows.size:
        raise KeyError(f"Unknown Assembly ID '{assembly_id}'")

    # Rotations and translations in operation table order
    oper_ids = {oper_id: i for i, oper_id in enumerate(oper["id"].as_array(str))}
    rotations = np.stack(
        [
            oper[f"matrix[{i}][{j}]"].as_array(float)
            for i in (1, 2, 3)
            for j in (1, 2, 3)
        ],
        -1,
    ).reshape(-1, 3, 3)
    translations = np.stack(
        [oper[f"vector[{i}]"].as_array(float) for i in (1, 2, 3)], -1
    )

    # Chain selection by label IDs
    extra_fields = list(kwargs.pop("extra_fields", None) or ())
    structure = pdbx.get_structure(
        cif,
        extra_fields=list(dict.fromkeys([*extra_fields, "label_asym_id"])),
        **kwargs,
    )
    chain_labels, chain_inverse = np.unique(
        structure.label_asym_id, return_inverse=True
    )
    chain_order = {label: index for index, label in enumerate(chain_labels)}

    copies, sym_ids = [], []
    sym_offsets = np.zeros(len(chain_order), dtype=int)

    for i in rows:
        chain_select = [
            chain_order[label]
            for label in gen_asym_lists[i].split(",")
            if label in chain_order
        ]
        chain_mask = np.zeros(len(chain_labels), dtype=bool)
        chain_mask[chain_select] = True
        atom_mask = chain_mask[chain_inverse]
        sub = structure[atom_mask]
        operations = [
            [oper_ids[op] for op in sequence]
            for sequence in mmcif_operations(gen_expressions[i])
        ]

        coord = np.empty((len(operations), *sub.coord.shape))
        for i, steps in enumerate(operations):
            coord[i] = sub.coord
            for step in steps:
                coord[i] = coord[i] @ rotations[step].T + translations[step]

        # Bond indices shifted for each copy
        bonds, sub.bonds = sub.bonds, None
        copy = struct.repeat(sub, coord)
        if bonds is not None:
            shift = len(sub) * np.arange(len(operations))[:, None, None] * [1, 1, 0]
            copy.bonds = struct.BondList(
                len(copy), (bonds.as_array()[None] + shift).reshape(-1, 3)
            )
        copies.append(copy)

        # Symmetry numbering continues across rows for each chain
        atom_offsets = sym_offsets[chain_inverse[atom_mask]]
        sym_ids.append((np.arange(len(operations))[:, None] + atom_offsets).ravel())
        sym_offsets[chain_mask] += len(operations)

    assembly = struct.concatenate(copies)
    sym_id = np.concatenate(sym_ids)
    order = np.argsort(sym_id, kind="stable")
    assembly = assembly[order]
    assembly.set_annotation("sym_id", sym_id[order])

    # Remove the temporary label annotation unless requested
    if "label_asym_id" not in extra_fields:
        assembly.del_annotation("label_asym_id")

    return assembly


@overload
def loads_assembly(
    text: str,
    fmt: Literal["mmcif", "pdb"] = "pdb",
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: Literal[False] = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray: ...


@overload
def loads_assembly(
    text: str,
    fmt: Literal["mmcif", "pdb"] = "pdb",
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: Literal[True] = True,
    **kwargs,  # noqa: ANN003
) -> tuple[AtomArray, Metadata]: ...


def loads_assembly(
    text: str,
    fmt: Literal["mmcif", "pdb"] = "pdb",
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: bool = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray | tuple[AtomArray, Metadata]:
    """Load one model from an in-memory biological assembly or asymmetric unit.

    For mmCIF, the first declared assembly is selected when `assembly_id` is omitted.
    Files without assembly records use the asymmetric unit (`"asu"`). Assembly copies
    receive unique chain IDs made from their source label chain ID and Biotite's
    symmetry ID. Their original label chain IDs are retained in the `asym_id`
    annotation. Sequence, author-ID, and polymer-type metadata are copied from each
    source chain to every physical chain ID. PDB input supports the asymmetric unit only
    and retains its original chain IDs.

    Arguments:
        text: Complete PDB or mmCIF file contents.
        assembly_id: Assembly identifier, `"asu"`, or `None` for the first
            declared mmCIF assembly. PDB accepts only `None` and `"asu"`.
        model_id: Zero-based model index.
        return_metadata: Return the parsed :class:`Metadata` with the atom array. Its
            microheterogeneous SEQRES positions are resolved against the array, as by
            :func:`protein.structure.resolve_seqres`.
        fmt: File format of `text`.
        kwargs: Additional Biotite reader options, such as `extra_fields` to
            keep annotations, `altloc` to resolve alternative locations, or
            `include_bonds` to attach bonds to the array. The `occupancy` annotation
            is always requested. For mmCIF, `use_author_fields` is fixed to `False`
            and must not be supplied here.
    """
    if fmt == "pdb":
        if assembly_id not in (None, "asu"):
            raise ValueError("PDB input supports assembly_id='asu' only")
        array = loads_array(text, fmt=fmt, model=model_id, **kwargs)
    elif fmt == "mmcif":
        cif = pdbx.CIFFile.read(io.StringIO(text))
        if assembly_id is None and "pdbx_struct_assembly_gen" not in cif.block:
            assembly_id = "asu"

        kwargs.setdefault("altloc", "first")
        kwargs["extra_fields"] = [*kwargs.get("extra_fields", []), "occupancy"]

        parse_kwargs = dict(
            model=model_id + 1,
            use_author_fields=False,
            **kwargs,
        )

        if assembly_id == "asu":
            array = pdbx.get_structure(cif, **parse_kwargs)
        else:
            array = mmcif_assembly(cif, assembly_id=assembly_id, **parse_kwargs)
    else:
        raise NotImplementedError(f"Unknown file format '{fmt}'.")

    if hasattr(array, "sym_id"):
        array.set_annotation("asym_id", array.chain_id)
        array.chain_id = np.char.add(
            array.asym_id.astype(str), array.sym_id.astype(str)
        )

    if not return_metadata:
        return array

    if fmt == "mmcif":
        metadata = mmcif_metadata(cif)
    else:
        metadata = loads_metadata(text, fmt=fmt)

    if hasattr(array, "asym_id"):
        asu = array[array.sym_id == 0]
        asu.chain_id = asu.asym_id
        seqres = resolve_seqres(metadata.seqres, asu)

        asym_ids = dict(run_zip(array.chain_id, array.asym_id))
        metadata = Metadata(
            methods=metadata.methods,
            resolution=metadata.resolution,
            seqres={
                chain_id: seqres[asym_id].copy()
                for chain_id, asym_id in asym_ids.items()
                if asym_id in seqres
            },
            auth_ids={
                chain_id: metadata.auth_ids[asym_id]
                for chain_id, asym_id in asym_ids.items()
                if asym_id in metadata.auth_ids
            },
            types={
                chain_id: metadata.types[asym_id]
                for chain_id, asym_id in asym_ids.items()
                if asym_id in metadata.types
            },
        )
    else:
        metadata.seqres = resolve_seqres(metadata.seqres, array)

    return array, metadata


@overload
def load_assembly(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: Literal[False] = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray: ...


@overload
def load_assembly(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: Literal[True] = True,
    **kwargs,  # noqa: ANN003
) -> tuple[AtomArray, Metadata]: ...


def load_assembly(
    filename: str | Path,
    fmt: Literal["mmcif", "pdb"] | None = None,
    model_id: int = 0,
    assembly_id: str | None = None,
    return_metadata: bool = False,
    **kwargs,  # noqa: ANN003
) -> AtomArray | tuple[AtomArray, Metadata]:
    """Load one model from a PDB or mmCIF assembly file.

    Arguments:
        filename: Path to an mmCIF or PDB file.
        fmt: File format override, or `None` to infer it from the filename suffix.
        model_id: Zero-based model index.
        assembly_id: Assembly identifier, `"asu"`, or `None` for the first
            declared mmCIF assembly. PDB accepts only `None` and `"asu"`.
        return_metadata: Return metadata remapped to the returned physical chain IDs.
        kwargs: Additional Biotite reader options forwarded to `loads_assembly`.
    """
    return loads_assembly(
        Path(filename).read_text(),
        fmt=resolve_format(filename, fmt),
        model_id=model_id,
        assembly_id=assembly_id,
        return_metadata=return_metadata,
        **kwargs,
    )
