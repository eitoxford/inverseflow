# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Protein structure processing for Biotite atom arrays."""

import warnings
from collections import defaultdict
from collections.abc import Iterator, Sequence

import numpy as np
from biotite.structure import Atom, AtomArray, AtomArrayStack

from protein.utils import run_zip, same_as_previous


def make_residue(
    res_name: str,
    res_id: int,
    atom_names: Sequence[str],
    coords: np.ndarray,
    chain_id: str = "A",
    ins_code: str = "",
    hetero: bool = False,
) -> AtomArray:
    """Create a residue atom array with inferred elements.

    Arguments:
        res_name: Three-letter residue name.
        res_id: Residue sequence ID.
        atom_names: Atom names of length :math:`A`. The first non-space
            character is used as the element.
        coords: Atom coordinates, with shape :math:`(A, 3)`.
        chain_id: Chain identifier.
        ins_code: Residue insertion code.
        hetero: Whether the residue is a HETATM residue.

    Returns:
        A new atom array with the supplied coordinates and annotations.
    """
    atoms = AtomArray(len(atom_names))
    atoms.coord = np.array(coords, dtype=np.float32, copy=True)
    atoms.chain_id[:] = chain_id
    atoms.res_id[:] = res_id
    atoms.ins_code[:] = ins_code
    atoms.res_name[:] = res_name
    atoms.hetero[:] = hetero
    atoms.atom_name = np.asarray(atom_names)
    atoms.element = np.asarray([name.strip()[0] for name in atom_names])
    return atoms


def iter_group(array: AtomArray, key: str | Sequence[str]) -> Iterator[AtomArray]:
    """Yield nonempty atom groups with common annotation values, sorted by key.

    Arguments:
        array: Atom array to group. Atoms need not be contiguous, and their order
            within each group is preserved.
        key: Annotation name, or names, used as the grouping key. With several names,
            groups are sorted as by :func:`numpy.lexsort`, i.e. by the last name, then
            the second to last, and so on.

    Yields:
        One atom array per distinct value; empty input yields no groups.
    """
    if len(array) == 0:
        return

    keys = [key] if isinstance(key, str) else list(key)
    values = [getattr(array, k) for k in keys]

    order = np.lexsort(values)

    same = np.ones(len(array), dtype=bool)
    for value in values:
        same &= same_as_previous(value[order])

    for group in np.split(order, np.flatnonzero(~same)[1:]):
        yield array[group]


def iter_chain(model: AtomArray) -> Iterator[AtomArray]:
    """Yield chains from `model` in chain-ID order, merging repeated IDs."""
    return iter_group(model, "chain_id")


def iter_residue(chain: AtomArray) -> Iterator[AtomArray]:
    """Yield residues from `chain` in sequence-ID, then insertion-code order.

    Atoms sharing a `res_id` and `ins_code` are grouped even when residue names or
    hetero flags differ, allowing microheterogeneity to be resolved later.
    """
    return iter_group(chain, ("ins_code", "res_id"))


def iter_atom(residue: AtomArray) -> Iterator[Atom]:
    """Yield atoms from `residue` in atom-name order.

    Raises:
        ValueError: An atom name occurs more than once (e.g. unresolved altlocs).
    """
    for atom in iter_group(residue, "atom_name"):
        if len(atom) == 1:
            yield atom[0]
        else:
            raise ValueError(f"atom {atom.atom_name[0]} is not unique")


def group_residues(array: AtomArray) -> tuple[AtomArray, np.ndarray]:
    """Sort atoms by residue and find residue starts.

    Residues are keyed by chain ID, sequence ID, and insertion code, in that order. The
    sort is stable, such that atoms keep their input order within each residue, and for
    a single chain `sorted_array[starts[i]:starts[i + 1]]` holds the atoms of the
    `i`-th residue yielded by :func:`iter_residue`. Residues of different chains are
    never merged.

    Returns:
        The sorted array and the residue start indices, with shape :math:`(R)`.
    """
    array = array[np.lexsort((array.ins_code, array.res_id, array.chain_id))]
    same = (
        same_as_previous(array.chain_id)
        & same_as_previous(array.res_id)
        & same_as_previous(array.ins_code)
    )
    return array, np.flatnonzero(~same)


def get_chain(model: AtomArray, chain_id: str) -> AtomArray | None:
    """Return atoms in `model` matching `chain_id` exactly, or None if absent."""
    chain = model[model.chain_id == chain_id]
    if len(chain) == 0:
        return None
    return chain


def get_residue(chain: AtomArray, res_id: int) -> AtomArray | None:
    """Return atoms in `chain` matching `res_id`, or None if absent.

    Residue names, insertion codes, and hetero flags do not affect selection.
    """
    residue = chain[chain.res_id == res_id]
    if len(residue) == 0:
        return None
    return residue


def get_atom(residue: AtomArray, name: str) -> Atom | None:
    """Return the atom in `residue` matching `name` exactly, or None if absent.

    Raises:
        KeyError: More than one atom has the requested name.
    """
    atom = residue[residue.atom_name == name]
    if len(atom) == 0:
        return None
    if len(atom) == 1:
        return atom[0]
    else:
        raise KeyError(f"atom {name} is not unique")


def get_unique[T](array: AtomArray, key: str, cast: type[T] | None = None) -> T:
    """Return the sole distinct value of annotation `key` in `array`.

    If `cast` is supplied, convert the value with that type before returning it.
    Raise `ValueError` for empty arrays or annotations with multiple distinct values.
    """
    unique = np.unique(getattr(array, key), axis=0, sorted=False)
    if unique.size == 1:
        if cast is None:
            return unique[0]
        else:
            return cast(unique[0])
    else:
        raise ValueError(f"array's {key} field is not unique")


def get_chain_id(chain: AtomArray) -> str:
    """Return the unique chain ID."""
    return get_unique(chain, "chain_id", str)


def get_residue_id(residue: AtomArray) -> int:
    """Return the unique integer sequence ID of `residue`."""
    return get_unique(residue, "res_id", int)


def get_residue_name(residue: AtomArray) -> str:
    """Return the unique residue name, stripped and uppercased."""
    return get_unique(residue, "res_name", str).strip().upper()


def get_residue_names(chain: AtomArray, starts: np.ndarray) -> np.ndarray:
    """Return the residue name of each residue of a chain, as :func:`get_residue_name`.

    Arguments:
        chain: Atoms with contiguous residues, as returned by :func:`group_residues`.
        starts: Start index of each residue, with shape :math:`(R)`.

    Returns:
        A string array of residue names, with shape :math:`(R)`.

    Raises:
        ValueError: A sequence ID has more than one residue name.
    """
    first = np.repeat(starts, np.diff(starts, append=len(chain)))
    if np.any(chain.res_name != chain.res_name[first]):
        raise ValueError("residue names are not unique per sequence ID")
    return np.char.upper(np.char.strip(chain.res_name[starts]))


def resolved_mask(
    array: AtomArray,
    drop_zero_occupancy: bool = True,
    drop_nan_coord: bool = True,
) -> np.ndarray:
    """Return the mask of atoms with positive occupancy and finite coordinates.

    Arguments:
        array: Atoms of length :math:`N > 0`.
        drop_zero_occupancy: Whether to drop zero-occupancy atoms.
        drop_nan_coord: Whether to drop atoms with NaN or infinite coordinates.

    Returns:
        A boolean mask with shape :math:`(N)`.
    """
    mask = np.ones(len(array), dtype=bool)

    # Drop zero-occupancy atoms
    if drop_zero_occupancy and hasattr(array, "occupancy"):
        mask &= array.occupancy > 0.0

    # Drop non-finite coordinates
    if drop_nan_coord:
        mask &= np.isfinite(array.coord).all(axis=-1)

    return mask


def micro_heterogeneity_mask(
    residue: AtomArray,
) -> np.ndarray:
    """Return the mask of atoms kept by micro-heterogeneity resolution.

    See :func:`sanitize_array` for the selection rules.

    Arguments:
        residue: Atoms sharing a chain and sequence ID of length :math:`N > 0`.

    Returns:
        A boolean mask with shape :math:`(N)`.
    """
    chain_id = residue.chain_id[0]
    res_id = residue.res_id[0]
    res_names = np.char.upper(np.char.strip(residue.res_name))

    mask = res_names == res_names[0]

    # Prefer first alternate location in alphabetical order
    if hasattr(residue, "altloc_id"):
        altloc_ids = np.char.strip(residue.altloc_id)
        shared = np.isin(altloc_ids, ["", ".", "?"])
        if not np.all(shared[mask]):
            unique = np.unique(altloc_ids[mask & ~shared], sorted=True)
            mask &= shared | (altloc_ids == unique[0])

    # Warn about remaining duplicate atoms
    kept = residue.atom_name[mask]
    duplicates = len(kept) - len(np.unique(kept))

    if duplicates > 0:
        warnings.warn(
            f"found {duplicates} duplicate atom names in residue {res_id} of chain {chain_id}",
            stacklevel=2,
        )

    return mask


def sanitize_array(
    array: AtomArray,
    drop_zero_occupancy: bool = True,
    drop_nan_coord: bool = True,
) -> AtomArray:
    """Sanitize every residue of `array`, sorted by chain ID and sequence ID.

    Residues are grouped as by :func:`group_residues`, such that residues of different
    chains are never merged. Within each residue, select the name of its first atom in
    `array`. For that name, collapse any alternate locations to a
    single one, keeping the first in alphabetical order. Atoms with a blank
    alternate-location ID are shared by every location. Remaining atoms sharing a name
    are kept, with a warning. Finally, drop zero-occupancy atoms and atoms with
    non-finite coordinates unless asked to keep them. Residues sharing a sequence ID but
    not an insertion code are kept, with a warning.

    Residues with a single residue name, no alternate locations, and no duplicate atom
    names are only subject to the occupancy and coordinate filters, applied to the
    whole array at once. The other residues also go through
    :func:`micro_heterogeneity_mask`.

    As residue names may change, SEQRES positions should be resolved (again) against the
    output with :func:`resolve_seqres`.

    Arguments:
        array: Atoms to sanitize. Empty input is returned as is.
        drop_zero_occupancy: Whether to drop zero-occupancy atoms, whose positions are
            unsupported by the experimental data.
        drop_nan_coord: Whether to drop atoms with NaN or infinite coordinates.
    """
    if len(array) == 0:
        return array

    array, starts = group_residues(array)
    first = np.repeat(starts, np.diff(starts, append=len(array)))

    # Warn about residues sharing a sequence ID
    duplicates = np.sum(
        same_as_previous(array.chain_id[starts])
        & same_as_previous(array.res_id[starts])
    )
    if duplicates > 0:
        warnings.warn(f"found {duplicates} duplicate sequence IDs", stacklevel=2)

    # Find residues with multiple conformers
    ambiguous = array.res_name != array.res_name[first]

    if hasattr(array, "altloc_id"):
        ambiguous |= ~np.isin(np.char.strip(array.altloc_id), ["", ".", "?"])

    order = np.lexsort((array.atom_name, first))
    same = same_as_previous(first[order]) & same_as_previous(array.atom_name[order])
    ambiguous[order] |= same

    # Select conformer
    mask = resolved_mask(array, drop_zero_occupancy, drop_nan_coord)

    ends = np.append(starts[1:], len(array))
    for i in np.flatnonzero(np.logical_or.reduceat(ambiguous, starts)):
        start, end = starts[i], ends[i]
        mask[start:end] &= micro_heterogeneity_mask(array[start:end])

    return array[mask]


def resolve_seqres(
    seqres: dict[str, list[str]],
    array: AtomArray | AtomArrayStack,
) -> dict[str, list[str]]:
    """Resolve SEQRES positions against the residues of an array.

    Each observed position is replaced by the names of the residues present at its
    sequence ID in `array`, joined by `|` in the order they appear there. Positions
    joining several codes by `|`, as returned by
    :func:`protein.io.mmcif_seqres`, are thus restricted to the observed ones.
    Positions of chains absent from `array` and unobserved positions are unchanged.
    When loading with `altloc="first"` or `altloc="occupancy"`, Biotite selects a
    single conformer, such that the position becomes its code. With `altloc="all"`,
    every code present is retained.

    Arguments:
        seqres: Mapping from label chain IDs to three-letter residue-code lists,
            indexed by one-based sequence IDs.
        array: Atoms whose `chain_id` and `res_id` annotations match `seqres`.

    Returns:
        A new mapping. The input is not modified.

    Raises:
        ValueError: A residue of a chain in `seqres` has a sequence ID outside it.

    Warns:
        UserWarning: A residue of `array` has names absent from the codes of its
            position, which are nevertheless kept. One warning is emitted per residue.
    """
    seqres = {chain_id: list(sequence) for chain_id, sequence in seqres.items()}

    # Residue names of each position, as an ordered set
    observed: dict[tuple[str, int], dict[str, None]] = defaultdict(dict)
    for chain_id, res_id, res_name in run_zip(
        array.chain_id.astype(str),
        array.res_id,
        np.char.upper(np.char.strip(array.res_name.astype(str))),
    ):
        observed[chain_id, res_id][res_name] = None

    for (chain_id, res_id), res_names in observed.items():
        sequence = seqres.get(chain_id)
        if sequence is None:
            continue
        if not 1 <= res_id <= len(sequence):
            raise ValueError(f"residue {res_id} of chain {chain_id} is outside SEQRES")
        options = sequence[res_id - 1].split("|")
        incompatible = [res_name for res_name in res_names if res_name not in options]
        if len(incompatible) > 0:
            warnings.warn(
                f"names {incompatible} for residue {res_id} of chain {chain_id} are "
                "incompatible with SEQRES",
                stacklevel=2,
            )
        sequence[res_id - 1] = "|".join(res_names)

    return seqres
