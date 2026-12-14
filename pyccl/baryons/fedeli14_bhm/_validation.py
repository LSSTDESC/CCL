"""Validation utilities for the Fedeli baryonic halo model."""

import numpy as np


def _validate_scalar(value: object, name: str) -> float:
    """Validate and return a finite real scalar.

    Args:
        value: Parameter value.
        name: Parameter name used in error messages.

    Returns:
        Parameter value as a Python float.

    Raises:
        ValueError: If the value is not a finite real scalar.
    """
    message = f"{name} must be a finite real scalar. Got {value!r}."

    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError(message)

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc

    if not np.isfinite(result):
        raise ValueError(message)

    return result
