# Copyright (c) 2026 Ellison Institute of Technology, Oxford
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See the LICENSE file.

"""Config models and utilities."""

import dataclasses
from dataclasses import is_dataclass
from functools import partial
from types import UnionType
from typing import Any, ClassVar, Literal, Protocol, Union, get_args
from typing import get_origin as _get_origin

import cattrs


class Dataclass(Protocol):
    """Dataclass instance protocol."""

    __dataclass_fields__: ClassVar[dict[str, Any]]


def from_dict[DC: Dataclass](data_cls: type[DC], data: dict[str, Any]) -> DC:
    """Instantiate a dataclass from a dictionary.

    Arguments:
        data_cls: A dataclass type.
        data: A dictionary.

    Returns:
        A `data_cls` instance.
    """
    conv = cattrs.Converter(forbid_extra_keys=True)
    conv.register_structure_hook_func(is_union, partial(structure_union, conv))

    return conv.structure(data, data_cls)


def to_dict(data: Dataclass, *, recursive: bool = True) -> dict[str, Any]:
    """Convert a dataclass instance to a dictionary.

    Arguments:
        data: A dataclass instance.
        recursive: Recurse into nested dataclasses, dicts, lists, and tuples when `True`.

    Returns:
        A dictionary representation of `data`.
    """
    if not is_dataclass(type(data)):
        return data
    elif recursive:
        return dataclasses.asdict(data)
    keys = [f.name for f in dataclasses.fields(data)]
    data = {k: getattr(data, k) for k in keys}
    return data


##########
# Typing #
##########


def get_origin(t: type) -> type:  # noqa: D103
    origin = _get_origin(t)
    return t if origin is None else origin


def is_union(t: type) -> bool:  # noqa: D103
    origin = get_origin(t)
    return origin is Union or origin is UnionType


def type_repr(t: type) -> str:  # noqa: D103
    origin = get_origin(t)
    args = get_args(t)

    if t is Ellipsis:
        return "..."
    elif t is type(None):
        return "None"
    elif get_origin(t) is Literal:
        return "{" + ", ".join(map(repr, args)) + "}"
    elif is_union(t):
        return "Union[" + ", ".join(map(type_repr, args)) + "]"

    r = getattr(origin, "__name__", repr(origin))

    if args:
        return r + "[" + ", ".join(map(type_repr, args)) + "]"
    else:
        return r


def structure_union(  # noqa: D103
    conv: cattrs.Converter,
    val: Any,  # noqa: ANN401
    u: UnionType,
) -> Any:  # noqa: ANN401
    matches = []

    for t in get_args(u):
        origin = get_origin(t)
        args = get_args(t)

        if t is type(None):
            if val is None:
                matches.append((t, 2, val))
        elif get_origin(t) is Literal:
            if val in args:
                matches.append((t, 2, val))
        else:
            try:
                if isinstance(val, origin):
                    score = 1
                else:
                    score = 0

                matches.append((t, score, conv.structure(val, t)))
            except Exception:  # noqa: BLE001, S110
                pass

    if len(matches) >= 1:
        best = max(score for _, score, _ in matches)
        matches = [(t, struct) for t, score, struct in matches if score == best]
        if len(matches) == 1:
            return matches[0][1]
        else:
            raise TypeError(f"Several type matches for value {val!r} in {type_repr(u)}")
    else:
        raise TypeError(f"Incompatible value {val!r} for {type_repr(u)}")
