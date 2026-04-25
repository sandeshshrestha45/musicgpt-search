"""Unwrap DynamoDB export types.

DynamoDB JSON exports wrap every value in a single-key dict indicating the
type:
    {"S": "hello"}              -> "hello"
    {"N": "123"}                -> 123  (or "123" if float-ish — we coerce)
    {"BOOL": true}              -> True
    {"NULL": true}              -> None
    {"L": [ {...}, {...} ]}     -> [unwrap(x) for x in ...]
    {"M": { "k": {...}, ... }}  -> {"k": unwrap(...)}
    {"SS": ["a", "b"]}          -> ["a", "b"]
    {"NS": ["1", "2"]}          -> [1, 2]
    {"B": "base64..."}          -> kept as str (we don't have binary fields here)

The real data uses S / N / L / M / NULL per the brief. We handle the rest
for robustness but don't rely on them.
"""

from __future__ import annotations

from typing import Any

# Single-key wrappers we recognize. Order matters only for determinism in tests.
_TYPE_KEYS = {"S", "N", "BOOL", "NULL", "L", "M", "SS", "NS", "BS", "B"}


def unwrap(node: Any) -> Any:
    """Recursively unwrap DynamoDB-style JSON. Idempotent on already-unwrapped data."""
    if node is None:
        return None

    if isinstance(node, list):
        return [unwrap(x) for x in node]

    if isinstance(node, dict):
        # Detect a single-key type wrapper.
        if len(node) == 1:
            (k,) = node.keys()
            if k in _TYPE_KEYS:
                v = node[k]
                if k == "S":
                    return v
                if k == "N":
                    # N values are strings per DynamoDB spec. Coerce to int if
                    # integral, else float. Fall back to the string if parsing fails.
                    try:
                        f = float(v)
                        return int(f) if f.is_integer() else f
                    except (TypeError, ValueError):
                        return v
                if k == "BOOL":
                    return bool(v)
                if k == "NULL":
                    return None
                if k == "L":
                    return [unwrap(x) for x in v]
                if k == "M":
                    return {kk: unwrap(vv) for kk, vv in v.items()}
                if k == "SS":
                    return list(v)
                if k == "NS":
                    return [float(x) if "." in str(x) else int(x) for x in v]
                if k in ("BS", "B"):
                    return v  # keep as-is

        # Plain dict — recurse into values.
        return {k: unwrap(v) for k, v in node.items()}

    # Primitive — pass through.
    return node


def first_str(node: Any) -> str | None:
    """Given a list or string from a DynamoDB L/S field, return the first string or None."""
    v = unwrap(node)
    if v is None:
        return None
    if isinstance(v, str):
        return v or None
    if isinstance(v, list):
        for x in v:
            if isinstance(x, str) and x:
                return x
    return None
