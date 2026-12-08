"""
product_qkernel.py — exact NumPy statevector of the ZZFeatureMap circuit WITHOUT its entangling ZZ terms (E22, docs/DECISIONS.md D-051).

Per repetition:  H on every qubit, then P(2 x_i) on every qubit; reps = 2.  The state is a product state, so the fidelity kernel
factorises over qubits and is classically cheap.  Same conventions (little-endian qubit order, bandwidth scaling) as src/fast_qkernel.py,
from which the helpers are reused; src/fast_qkernel.py is NOT modified.  Equality with a Qiskit circuit is asserted in tests/test_product_qkernel.py.
"""
import numpy as np

from src.fast_qkernel import _bits, _hadamard


def statevectors_product(X, n_qubits=8, reps=2, bandwidth=1.0):
    """psi(bandwidth * x) for every row of X -> complex128 array (n_samples, 2**n_qubits)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64)) * bandwidth
    Z, H = _bits(n_qubits), _hadamard(n_qubits)
    D = np.exp(1j * (2.0 * X @ Z.T))
    psi = np.full((len(X), 2 ** n_qubits), 1.0 / np.sqrt(2 ** n_qubits), dtype=np.complex128) * D
    for _ in range(reps - 1):
        psi = (psi @ H.T) * D
    return psi
