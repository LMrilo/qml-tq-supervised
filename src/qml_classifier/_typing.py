"""Internal type aliases used across encoding/ansatz/models."""

from typing import Union

import numpy as np

ArrayLike = Union[np.ndarray, "torch.Tensor"]
"""Numeric array-like accepted by encoding/ansatz primitives.

The ``torch.Tensor`` arm is a forward reference (string) so encoding and
ansatz subpackages do not need a hard ``torch`` import for type annotations.
``torch`` is imported only by modules that use it at runtime (the VQC and
the classical NN). Static type checkers resolve the forward reference by
importing torch at type-check time.
"""
