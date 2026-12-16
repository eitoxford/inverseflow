# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Logging utils."""

import logging

from tqdm import tqdm


class TqdmLoggingHandler(logging.StreamHandler):
    """Logging handler that writes through `tqdm.write` while a bar is active.

    When no progress bar is live, it falls back to the plain `StreamHandler`
    behavior, so records keep their usual stream and terminator.
    """

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D102
        if tqdm._instances:  # noqa: SLF001
            try:
                tqdm.write(self.format(record), file=self.stream)
            except Exception:
                self.handleError(record)
        else:
            super().emit(record)


def set_logging_config(
    level: int = logging.INFO,
    format: str = "%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt: str = "%H:%M:%S",
    **kwargs,  # noqa: ANN003
) -> None:
    """Set the logging config."""
    logging.basicConfig(
        level=level,
        format=format,
        datefmt=datefmt,
        handlers=[TqdmLoggingHandler()],
        **kwargs,
    )
