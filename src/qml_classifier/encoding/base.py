"""Abstract base class defining the contract all encodings must satisfy."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from qml_classifier._typing import ArrayLike


class BaseEncoding(ABC):
    """Contract for quantum feature encodings.

    Every concrete encoding applies a fixed sequence of gates inside a
    PennyLane QNode that maps classical input features onto qubit states.
    Encodings are stateless: no instance state is modified during apply(),
    so a single instance can be reused across QNode calls without side-effects.

    Note on n_params signature:
        decision_log.md section 10 specifies n_params(n_qubits, n_layers) for
        both encoding and ansatz. BaseEncoding intentionally omits n_layers:
        encodings are applied once per sample with no notion of layer depth, so
        n_layers would be a meaningless argument always ignored. BaseAnsatz uses
        the full n_params(n_qubits, n_layers) signature where n_layers is
        semantically meaningful.
    """

    @abstractmethod
    def apply(self, inputs: ArrayLike, wires: Sequence[int]) -> None:
        """Apply encoding gates to the current quantum circuit.

        Must be called inside a PennyLane QNode context. Mutates the circuit
        by adding gates; returns nothing.

        Args:
            inputs: 1-D array of encoded feature values, shape ``(len(wires),)``.
                For angle-based encodings, expected range is ``[0, π]`` after
                preprocessing; values outside this range are not rejected but
                may reduce discriminative power.
            wires: Sequence of wire indices, one per input feature.

        Raises:
            ValueError: If ``len(inputs) != len(wires)``.
        """

    @abstractmethod
    def n_params(self, n_qubits: int) -> int:
        """Number of trainable parameters introduced by this encoding.

        Used by the VQC to compute the total trainable parameter count for
        comparison with the parameter-matched classical baseline. Pure data
        encodings (AngleEncoding, IQPEncoding) return 0 because their gate
        angles are input features, not optimisation variables.

        Args:
            n_qubits: Number of qubits in the circuit.

        Returns:
            Count of trainable optimisation variables in the encoding layer.
        """
