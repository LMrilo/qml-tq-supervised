"""Deterministic seeding utilities for reproducible experiments.

All functions are safe for use in multiprocessing workers because seed
derivation uses hashlib (stable across processes) rather than Python's
built-in hash() (which is randomised per-process via PYTHONHASHSEED).
"""

import hashlib
import random
import struct

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Set all global RNGs to a deterministic state.

    Covers Python's ``random`` module, NumPy's legacy API, and PyTorch
    (CPU and all available CUDA devices).

    Args:
        seed: Non-negative integer seed value.

    Raises:
        ValueError: If ``seed`` is negative.

    Note:
        ``torch.backends.cudnn.deterministic`` and
        ``torch.backends.cudnn.benchmark`` are intentionally left at their
        defaults.  Forcing cuDNN determinism incurs a non-trivial runtime
        penalty and is unnecessary here: reproducibility is achieved through
        the multi-seed aggregation protocol (10 outer seeds), which gives
        stable statistics without requiring bit-exact GPU output.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def derive_seed(base: int, *parts: int | str) -> int:
    """Derive a deterministic child seed from a base seed and identifiers.

    Uses SHA-256 so the result is stable across processes regardless of
    ``PYTHONHASHSEED``.  Each part is tagged by type before hashing to
    prevent collisions between ``derive_seed(0, 1)`` and
    ``derive_seed(0, "1")``.

    Args:
        base: Non-negative integer base seed.
        *parts: Zero or more ``int`` or ``str`` qualifiers (e.g. fold index,
            repetition index, config name).

    Returns:
        A uint32 child seed derived deterministically from the inputs.

    Raises:
        ValueError: If ``base`` is negative.
        TypeError: If any element of ``parts`` is not ``int`` or ``str``.
    """
    if base < 0:
        raise ValueError(f"base must be non-negative, got {base}")

    h = hashlib.sha256()
    h.update(struct.pack(">q", base))

    for part in parts:
        if isinstance(part, int):
            h.update(b"\x00")  # type tag: int
            h.update(struct.pack(">q", part))
        elif isinstance(part, str):
            h.update(b"\x01")  # type tag: str
            encoded = part.encode("utf-8")
            h.update(struct.pack(">I", len(encoded)))  # length-prefix to avoid boundary ambiguity
            h.update(encoded)
        else:
            raise TypeError(
                f"parts must be int or str, got {type(part).__name__!r}"
            )

    return struct.unpack(">I", h.digest()[:4])[0]


def make_rng(seed: int) -> np.random.Generator:
    """Create an isolated NumPy Generator without touching global RNG state.

    Use this inside worker processes or anywhere a local source of
    randomness is needed without side-effects on the global numpy state.

    Args:
        seed: Non-negative integer seed value.

    Returns:
        A fresh ``numpy.random.Generator`` seeded deterministically.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(seed)
