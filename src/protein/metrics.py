# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Sequence and backbone metrics used to evaluate InverseFlow designs."""

import numpy as np
from biotite.structure import AtomArray, CellList
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment

__all__ = [
    "rmsd",
    "match_chains",
    "sequence_codes",
    "known_positions",
    "residue_recovery",
    "marginal_recovery",
    "marginal_diversity",
    "pair_recovery",
    "prepare_geometry",
    "physical_properties",
]


def rmsd(x: ArrayLike, y: ArrayLike, *, align: bool = False) -> np.ndarray:
    """Compute the root-mean-square distance between corresponding points.

    Use `match_chains` to pair atoms when equivalent chains may be permuted.

    Arguments:
        x: Query coordinates, with shape :math:`(*, N, D)`.
        y: Target coordinates, with shape :math:`(*, N, D)`.
        align: Fit a rigid Kabsch rotation and translation before scoring.

    Returns:
        The RMSD in angstroms, with shape :math:`(*)`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if align:
        rotation, translation = kabsch_align(x, y)
        x = x @ rotation + translation
    return np.sqrt(np.mean(np.sum(np.square(x - y), axis=-1), axis=-1))


def kabsch_align(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a rigid transform from the query coordinates to the target.

    Arguments:
        x: Query coordinates, with shape :math:`(*, N, D)`.
        y: Target coordinates, with shape :math:`(*, N, D)`, in the same point order.

    Returns:
        A rotation, with shape :math:`(*, D, D)`, and translation, with shape
        :math:`(*, 1, D)`. Apply them as `x @ rotation + translation`.
    """
    x_center = x.mean(axis=-2, keepdims=True)
    y_center = y.mean(axis=-2, keepdims=True)
    u, _, vh = np.linalg.svd((x - x_center).mT @ (y - y_center))
    u[..., -1] *= np.sign(np.linalg.det(u @ vh))[..., None]
    rotation = u @ vh
    return rotation, y_center - x_center @ rotation


def _pair_chains(
    x_chains: ArrayLike,
    y_chains: ArrayLike,
    x_keys: ArrayLike,
    y_keys: ArrayLike,
    mapping: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair atoms by key within each matched chain, in target order."""
    x_chains, y_chains = np.asarray(x_chains), np.asarray(y_chains)
    x_keys, y_keys = np.asarray(x_keys), np.asarray(y_keys)
    x_index, y_index = [], []
    for target, query in enumerate(mapping):
        x_points = np.flatnonzero(x_chains == query)
        y_points = np.flatnonzero(y_chains == target)
        _, x_common, y_common = np.intersect1d(
            x_keys[x_points], y_keys[y_points], return_indices=True
        )
        order = np.argsort(y_common, kind="stable")
        x_index.append(x_points[x_common[order]])
        y_index.append(y_points[y_common[order]])
    return np.concatenate(x_index), np.concatenate(y_index)


def _chain_moments(
    x: np.ndarray, chains: np.ndarray, num_chains: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute each chain's centroid and symmetric covariance square root."""
    centres = np.zeros((num_chains, x.shape[-1]))
    covariance = np.zeros((num_chains, x.shape[-1], x.shape[-1]))
    for chain in range(num_chains):
        atoms = x[chains == chain]
        if not len(atoms):
            continue
        centres[chain] = atoms.mean(axis=0)
        centred = atoms - centres[chain]
        covariance[chain] = centred.T @ centred / len(atoms)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    shapes = (vectors * np.sqrt(np.maximum(eigenvalues, 0))[..., None, :]) @ vectors.mT
    return centres, shapes


def _chain_costs(
    x_moments: tuple[np.ndarray, np.ndarray],
    y_moments: tuple[np.ndarray, np.ndarray],
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Squared centre distance plus squared shape difference, both in Å².

    Shape is the covariance square root in the common coordinate frame.
    Costs depend on each chain's ellipsoid, independently of atom ordering.
    """
    centres_x, shapes_x = x_moments
    centres_y, shapes_y = y_moments
    centres = (centres_x @ R + t)[None] - centres_y[:, None]
    shapes = (R.T @ shapes_x @ R)[None] - shapes_y[:, None]
    return np.sum(centres**2, axis=-1) + np.sum(shapes**2, axis=(-2, -1))


def match_chains(
    x: ArrayLike,
    y: ArrayLike,
    x_chains: ArrayLike,
    y_chains: ArrayLike,
    x_keys: ArrayLike,
    y_keys: ArrayLike,
    entities: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Match equivalent chains and pair their atoms by key.

    For each possible match of an anchor chain, fit the query rigidly and assign
    equivalent chains by centroid and covariance shape. Keep the assignment with
    the lowest fitted RMSD. Fall back to the original chain order if no complete
    assignment is feasible.

    Arguments:
        x: Query coordinates, with shape :math:`(N, D)`.
        y: Target coordinates, with shape :math:`(M, D)`.
        x_chains: Zero-based chain index of each query atom, with shape :math:`(N)`.
        y_chains: Zero-based chain index of each target atom, with shape :math:`(M)`.
        x_keys: Key for each query atom, unique within its chain, with shape :math:`(N)`.
        y_keys: Key for each target atom, with shape :math:`(M)`, in the same key space
            as `x_keys`.
        entities: Entity ID per chain, with shape :math:`(C)`, in the same chain order
            in both structures. Chains with the same entity ID are interchangeable.

    Returns:
        Query and target atom indices for shared keys, each with shape :math:`(P)`,
        in target order. Index the coordinates with these arrays and call `rmsd`
        with `align=True`.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_chains, y_chains = np.asarray(x_chains), np.asarray(y_chains)
    entities = np.asarray(entities)
    x_keys, y_keys = np.asarray(x_keys), np.asarray(y_keys)

    identity = np.arange(len(entities))
    counts = np.bincount(entities)
    if counts.max(initial=1) == 1:
        return _pair_chains(x_chains, y_chains, x_keys, y_keys, identity)

    sizes = np.bincount(y_chains, minlength=len(entities))
    x_moments = _chain_moments(x, x_chains, len(entities))
    y_moments = _chain_moments(y, y_chains, len(entities))
    keys_x = [set(x_keys[x_chains == chain].tolist()) for chain in identity]
    keys_y = [set(y_keys[y_chains == chain].tolist()) for chain in identity]
    allowed = np.array(
        [
            [
                entities[i] == entities[j] and not keys_y[i].isdisjoint(keys_x[j])
                for j in identity
            ]
            for i in identity
        ]
    )

    # 1. Choose the target anchor
    anchor = min(identity, key=lambda chain: (counts[entities[chain]], -sizes[chain]))

    # 2. Align the query using each possible chain from the anchor's entity
    best, lowest = None, np.inf
    for candidate in np.flatnonzero(entities == entities[anchor]):
        start = identity.copy()
        start[anchor] = candidate
        x_anchor, y_anchor = _pair_chains(x_chains, y_chains, x_keys, y_keys, start)
        anchored = y_chains[y_anchor] == anchor
        if anchored.sum() < 3:  # noqa: PLR2004
            continue
        R, t = kabsch_align(x[x_anchor[anchored]], y[y_anchor[anchored]])

        # 3. Match chains using their cached centres and ellipsoid shapes
        cost = _chain_costs(x_moments, y_moments, R, t)
        cost[~allowed] = np.inf
        cost[anchor, identity != candidate] = np.inf
        try:
            _, mapping = linear_sum_assignment(cost)
        except ValueError:  # No complete assignment satisfies the pairing constraints
            continue

        # 4. Align all paired atoms and keep the assignment with the lowest RMSD
        x_index, y_index = _pair_chains(x_chains, y_chains, x_keys, y_keys, mapping)
        distance = rmsd(x[x_index], y[y_index], align=True)
        if distance < lowest:
            best, lowest = (x_index, y_index), distance

    if best is None:
        return _pair_chains(x_chains, y_chains, x_keys, y_keys, identity)
    return best


def sequence_codes(sequences: list[str], length: int) -> np.ndarray:
    """Encode aligned residue sequences as ASCII codes.

    Arguments:
        sequences: A list of `S` aligned residue strings without chain separators.
        length: Number of positions in each sequence.

    Returns:
        An array of unsigned 8-bit ASCII codes, with shape :math:`(S, L)`,
        where `L` is `length`.
    """
    return np.stack(
        [
            np.frombuffer(sequence.encode("ascii"), dtype=np.uint8).reshape(length)
            for sequence in sequences
        ]
    )


def known_positions(native: str) -> np.ndarray:
    """Identify known positions in a native sequence.

    Arguments:
        native: An aligned native sequence of length `L`, without chain separators.

    Returns:
        A boolean mask, with shape :math:`(L)`, that is false at `X` and gaps (`-`).
    """
    codes = np.frombuffer(native.encode("ascii"), dtype=np.uint8)
    return (codes != ord("X")) & (codes != ord("-"))


def residue_recovery(sequences: list[str], native: str) -> np.ndarray:
    """Compute native recovery at each residue position.

    Arguments:
        sequences: Aligned design sequences in backbone order, without chain separators.
        native: Native sequence in the same order.

    Returns:
        Match fraction over designs, with shape :math:`(L)`. Native `X` and gaps
        have a match fraction of NaN.
    """
    samples = sequence_codes(sequences, len(native))
    reference = np.frombuffer(native.encode("ascii"), dtype=np.uint8)
    recovery = np.mean(samples == reference, axis=0)
    recovery[~known_positions(native)] = np.nan
    return recovery


def marginal_recovery(sequences: list[str], native: str) -> float:
    """Compute average native recovery over designs and known positions.

    Arguments:
        sequences: Aligned design sequences in backbone order, without chain separators.
        native: Native sequence in the same order.

    Returns:
        Mean match fraction, or NaN when every native position is unknown or gapped.
    """
    recovery = residue_recovery(sequences, native)
    known = recovery[np.isfinite(recovery)]
    return known.mean() if known.size else np.nan


def marginal_diversity(sequences: list[str], *, native: str | None = None) -> float:
    """Compute the mean fraction of differing positions over distinct design pairs.

    Arguments:
        sequences: Aligned design sequences of equal length, without chain separators.
        native: Optional native sequence defining which positions to include.
            Native `X` and gaps are excluded.

    Returns:
        Mean pairwise diversity. One design has diversity zero at scored positions.
    """
    length = len(sequences[0]) if native is None else len(native)
    samples = sequence_codes(sequences, length)
    if native is not None:
        samples = samples[:, known_positions(native)]
    count, length = samples.shape
    if not length:
        return np.nan
    elif count == 1:
        return 0.0

    # Count agreements without enumerating pairs of designs
    keys = samples + 256 * np.arange(length)
    frequencies = np.bincount(keys.ravel(), minlength=256 * length).reshape(length, 256)
    agreements = (frequencies * (frequencies - 1)).sum(axis=1) / (count * (count - 1))

    return 1 - agreements.mean()


def pair_recovery(
    designs: list[str], native: str, ca: ArrayLike
) -> dict[str, float | int | None]:
    """Compute joint native recovery and Pearson correlation by C-alpha distance.

    Native `X` and gaps are excluded. Pairs with a constant recovery indicator
    contribute zero correlation. Distance bins are `0_8`, `8_16`, and `16_inf`, in angstroms.

    Arguments:
        designs: Aligned design sequences in backbone order, without chain separators.
        native: Native sequence in the same order.
        ca: C-alpha coordinates in native sequence order, with shape :math:`(L, 3)`.

    Returns:
        Pair count, mean joint recovery, and mean correlation for each distance bin.
        Empty bins have a count of zero and mean values of `None`.
    """
    samples = sequence_codes(designs, len(native))
    known = known_positions(native)
    ca = np.asarray(ca, dtype=np.float64)[known]

    reference = np.frombuffer(native.encode("ascii"), dtype=np.uint8)
    hits = (samples[:, known] == reference[known]).astype(np.int64)
    n_designs, n_positions = hits.shape
    i, j = np.triu_indices(n_positions, 1)
    distances = np.linalg.vector_norm(ca[i] - ca[j], axis=-1)
    bins = np.digitize(distances, [8.0, 16.0])

    counts = hits.sum(axis=0)
    both = (hits.T @ hits)[i, j]
    product = counts[i] * counts[j]
    variance = counts * (n_designs - counts)
    correlation = (n_designs * both - product) / np.sqrt(
        np.maximum(1, variance[i] * variance[j])
    )

    result = {}
    for index, label in enumerate(("0_8", "8_16", "16_inf")):
        members = bins == index
        count = int(members.sum())
        result[f"pair_count:{label}"] = count
        result[f"pair_recovery:{label}"] = (
            both[members].mean() / n_designs if count else None
        )
        result[f"pair_recovery_correlation:{label}"] = (
            correlation[members].mean() if count else None
        )
    return result


STANDARD = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = "AVILMFWY"
POLAR = "STNQDEKRH"
POSITIVE = "KR"
NEGATIVE = "DE"


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    return values[mask].mean() if mask.any() else None


def prepare_geometry(
    backbone: AtomArray | ArrayLike, *, hse_radius_angstrom: float = 13.0
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare half-sphere counts and nearby pairs for a complete backbone.

    Arguments:
        backbone: Coordinates, with shape :math:`(L, 4, 3)`, or an AtomArray. Atom slots
            are ordered N, CA, C, O for each residue.
        hse_radius_angstrom: Radius in angstroms for the half-sphere and charge
            neighborhoods.

    Returns:
        A tuple of half-sphere counts, with shape :math:`(L)`, and ordered
        pairs of neighboring residue indices, with shape :math:`(P, 2)`.
    """
    if isinstance(backbone, AtomArray):
        coords = np.asarray(backbone.coord, dtype=np.float64).reshape(-1, 4, 3)
    else:
        coords = np.asarray(backbone, dtype=np.float64)
    n_atom, ca, c_atom, _ = np.moveaxis(coords, 1, 0)

    # Ideal tetrahedral CB direction: away from N and C, tilted towards N x C.
    n, c = _unit(n_atom - ca), _unit(c_atom - ca)
    direction = -np.sqrt(1 / 3) * _unit(n + c) + np.sqrt(2 / 3) * _unit(np.cross(n, c))

    # Pairs of CAs within the radius. HSE-up keeps those in front of the side chain.
    near = CellList(ca, cell_size=hse_radius_angstrom).get_atoms(
        ca, radius=hse_radius_angstrom, result_format=CellList.Result.MASK
    )
    np.fill_diagonal(near, False)
    pairs = np.argwhere(near)
    i, j = pairs.T
    front = np.einsum("kd,kd->k", ca[j] - ca[i], direction[i]) > 0
    return np.bincount(i[front], minlength=len(ca)), pairs


def physical_properties(
    sequence: str, hse_up: np.ndarray, pairs: np.ndarray
) -> dict[str, float | None]:
    """Compute hydrophobic burial, charge burial, and charge pairing.

    Burial is the difference in mean half-sphere counts between hydrophobic and
    polar residues or between charged and standard residues. Pairing averages like
    minus opposite neighbors over charged residues.

    Arguments:
        sequence: Residue string in backbone order.
        hse_up: Half-sphere counts from `prepare_geometry`, with shape :math:`(L)`.
        pairs: Ordered pairs of nearby residues, with shape :math:`(P, 2)`.

    Returns:
        A dictionary of metric values. A metric whose residue group is empty has
        the value `None`.
    """
    letters = np.asarray(list(sequence)).reshape(hse_up.shape)
    charge = np.isin(letters, list(POSITIVE)).astype(int)
    charge -= np.isin(letters, list(NEGATIVE))
    charged = charge != 0

    # Hydrophobic side chains should point into the protein more than polar ones.
    hydrophobic = _mean(hse_up, np.isin(letters, list(HYDROPHOBIC)))
    polar = _mean(hse_up, np.isin(letters, list(POLAR)))
    # Charged side chains should point out more than the average residue.
    charged_mean = _mean(hse_up, charged)
    standard = _mean(hse_up, np.isin(letters, list(STANDARD)))
    # Around each charge, like charges count +1 and opposite charges -1.
    i, j = pairs.T
    around = np.bincount(i, weights=charge[j], minlength=len(letters))
    return {
        "hydrophobic_burial": None
        if hydrophobic is None or polar is None
        else hydrophobic - polar,
        "charge_burial": None if charged_mean is None else charged_mean - standard,
        "charge_pairing": _mean(charge * around, charged),
    }
