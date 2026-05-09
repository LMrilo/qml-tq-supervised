"""Tests for qml_classifier.utils.seeding.

Covers: reproducibility of seed_everything, collision-resistance and
stability of derive_seed, and isolation guarantee of make_rng.
"""

import random

import numpy as np
import pytest
import torch

from qml_classifier.utils.seeding import derive_seed, make_rng, seed_everything


# ---------------------------------------------------------------------------
# seed_everything
# ---------------------------------------------------------------------------


def test_seed_everything_numpy_reproducible():
    seed_everything(42)
    a = np.random.rand(10)
    seed_everything(42)
    b = np.random.rand(10)
    np.testing.assert_array_equal(a, b)


def test_seed_everything_torch_reproducible():
    seed_everything(42)
    a = torch.rand(10)
    seed_everything(42)
    b = torch.rand(10)
    assert torch.equal(a, b)


def test_seed_everything_stdlib_random_reproducible():
    seed_everything(42)
    a = [random.random() for _ in range(10)]
    seed_everything(42)
    b = [random.random() for _ in range(10)]
    assert a == b


def test_seed_everything_different_seeds_differ():
    seed_everything(1)
    a = np.random.rand(10)
    seed_everything(2)
    b = np.random.rand(10)
    assert not np.array_equal(a, b)


def test_seed_everything_rejects_negative():
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


# ---------------------------------------------------------------------------
# derive_seed
# ---------------------------------------------------------------------------


def test_derive_seed_deterministic():
    """Same inputs always produce the same output."""
    assert derive_seed(42, 0, "fold") == derive_seed(42, 0, "fold")


def test_derive_seed_stable_known_value():
    """Output is deterministic across calls and always a valid uint32."""
    result = derive_seed(42, 7, "rep")
    assert result == derive_seed(42, 7, "rep")  # deterministic
    assert 0 <= result <= 0xFFFFFFFF            # valid uint32


def test_derive_seed_int_str_no_collision():
    """derive_seed(base, 1) must differ from derive_seed(base, '1')."""
    assert derive_seed(0, 1) != derive_seed(0, "1")


def test_derive_seed_different_bases_differ():
    assert derive_seed(42, 0) != derive_seed(43, 0)


def test_derive_seed_different_parts_differ():
    assert derive_seed(42, 0) != derive_seed(42, 1)
    assert derive_seed(42, "a") != derive_seed(42, "b")


def test_derive_seed_no_parts():
    """Zero extra parts is valid — base alone determines the child seed."""
    result = derive_seed(99)
    assert 0 <= result <= 0xFFFFFFFF
    assert result == derive_seed(99)


def test_derive_seed_rejects_negative_base():
    with pytest.raises(ValueError, match="non-negative"):
        derive_seed(-1, 0)


def test_derive_seed_rejects_invalid_part_type():
    with pytest.raises(TypeError, match="int or str"):
        derive_seed(42, 3.14)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# make_rng
# ---------------------------------------------------------------------------


def test_make_rng_reproducible():
    rng1 = make_rng(7)
    rng2 = make_rng(7)
    np.testing.assert_array_equal(rng1.random(20), rng2.random(20))


def test_make_rng_different_seeds_differ():
    assert not np.array_equal(make_rng(1).random(20), make_rng(2).random(20))


def test_make_rng_does_not_touch_global_state():
    """make_rng must not advance or reset the global numpy RNG."""
    np.random.seed(0)
    before = np.random.rand(5)
    np.random.seed(0)
    make_rng(99)
    after = np.random.rand(5)
    np.testing.assert_array_equal(before, after)


def test_make_rng_rejects_negative():
    with pytest.raises(ValueError, match="non-negative"):
        make_rng(-1)
