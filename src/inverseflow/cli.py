# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""InverseFlow: Inverse Folding with Assignment Flow Matching"""

import argparse

from inverseflow.iflow import ifold_parser, iscore_parser
from inverseflow.utils.logging import set_logging_config


def parser() -> argparse.ArgumentParser:
    """Create the command parser."""
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "ifold",
        help="Redesign sequences for PDB/mmCIF files",
        parents=[ifold_parser()],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    commands.add_parser(
        "iscore",
        help="Score FASTA sequences against a PDB/mmCIF backbone",
        parents=[iscore_parser()],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return root


def main(argv: list[str] | None = None) -> None:
    """Run inverse-folding inference."""
    set_logging_config()

    args = parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
