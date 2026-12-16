# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Constants shared across the parsing modules."""

# Canonical amino-acid heavy atoms in the CCD (minus OXT)
AA_HEAVY_ATOMS = {
    "ALA": ("N", "CA", "C", "O", "CB"),
    "CYS": ("N", "CA", "C", "O", "CB", "SG"),
    "ASP": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "GLU": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "PHE": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "GLY": ("N", "CA", "C", "O"),
    "HIS": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "LYS": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "LEU": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "MET": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "ASN": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "PRO": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "GLN": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "ARG": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "SER": ("N", "CA", "C", "O", "CB", "OG"),
    "THR": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "VAL": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
    "TRP": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "TYR": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "UNK": ("N", "CA", "C", "O"),
}  # fmt: skip

# Canonical one-letter amino-acid codes in the IUPAC standard
AA_1TO3 = {
    "A": "ALA",  # alanine
    "C": "CYS",  # cysteine
    "D": "ASP",  # aspartate
    "E": "GLU",  # glutamate
    "F": "PHE",  # phenylalanine
    "G": "GLY",  # glycine
    "H": "HIS",  # histidine
    "I": "ILE",  # isoleucine
    "K": "LYS",  # lysine
    "L": "LEU",  # leucine
    "M": "MET",  # methionine
    "N": "ASN",  # asparagine
    "P": "PRO",  # proline
    "Q": "GLN",  # glutamine
    "R": "ARG",  # arginine
    "S": "SER",  # serine
    "T": "THR",  # threonine
    "V": "VAL",  # valine
    "W": "TRP",  # tryptophan
    "Y": "TYR",  # tyrosine
    "X": "UNK",  # unknown
}
AA_3TO1 = {v: k for k, v in AA_1TO3.items()}
AA_3TO1_EXTENDED = {
    **AA_3TO1,
    "MSE": "M",  # selenomethionine
}
