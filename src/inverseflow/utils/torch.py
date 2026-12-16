# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

r"""PyTorch utilities."""

import functools
from collections.abc import Callable

import torch

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def deepto[T](tree: T, **kwargs) -> T:  # noqa: ANN003
    """Perform nested tensor dtype/device conversion."""
    if torch.is_tensor(tree):
        return tree.to(**kwargs)
    elif isinstance(tree, dict):
        return {k: deepto(v, **kwargs) for k, v in tree.items()}
    elif isinstance(tree, (list, tuple)):
        return type(tree)(deepto(v, **kwargs) for v in tree)
    else:
        return tree


def compiler_disable[F: Callable](fn: F) -> F:
    """Exclude a function from compilation, like `torch.compiler.disable`.

    `torch.compiler.disable` imports Dynamo when applied, which takes seconds, so
    decorating a function at import time slows down every importer, even those that
    never compile. Here, the function is only wrapped by `torch.compiler.disable`
    when called while compiling, which implies Dynamo is already imported, and runs
    as is otherwise.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        if torch.compiler.is_compiling():
            return torch.compiler.disable(fn)(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper
