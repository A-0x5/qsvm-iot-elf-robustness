"""
fast_qkernel.py — exact NumPy statevector of Qiskit's ZZFeatureMap (reps, linear/full entanglement).

Why: the adaptive attack (experiments/16) needs ~10^6 state evaluations; Qiskit's per-circuit overhead
(~10 ms) is the bottleneck.  Per repetition the circuit is  H^{(x)n} -> diagonal phase, so the state is
    psi = D(x) H D(x) H |0>,   D(x)[z] = exp(i * ( sum_i 2 x_i z_i + sum_{(i,j)} 2 (pi - x_i)(pi - x_j) (z_i XOR z_j) ))
(P(2 x_i) on every qubit; CX(i,j) P(2 (pi-x_i)(pi-x_j)) CX(i,j) on every entangled pair).
Equality with Qiskit is asserted in tests/test_fast_qkernel.py (max |difference| < 1e-12) and, end to end, by the
refit check of experiments/10_robustness.py (stored test metrics reproduced to 5e-6).
"""
import itertools
import numpy as np


def _bits(n):
    z = np.arange(2 ** n)
    return ((z[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)        # bit q = qubit q (little-endian)


def _hadamard(n):
    H1 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    H = np.array([[1.0]])
    for _ in range(n):
        H = np.kron(H1, H)
    return H


def _pairs(n, entanglement):
    if entanglement == "linear":
        return [(i, i + 1) for i in range(n - 1)]
    if entanglement == "full":
        return list(itertools.combinations(range(n), 2))
    raise ValueError(entanglement)


_CACHE = {}


def _consts(n, entanglement):
    key = (n, entanglement)
    if key not in _CACHE:
        Z = _bits(n)
        pr = _pairs(n, entanglement)
        X = np.stack([np.abs(Z[:, i] - Z[:, j]) for i, j in pr], axis=1)          # z_i XOR z_j, (2^n, n_pairs)
        _CACHE[key] = (Z, np.array(pr), X, _hadamard(n))
    return _CACHE[key]


def statevectors_fast(X, n_qubits=8, reps=2, entanglement="linear", bandwidth=1.0):
    """psi(bandwidth * x) for every row of X -> complex128 array (n_samples, 2**n_qubits)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64)) * bandwidth
    Z, pr, XOR, H = _consts(n_qubits, entanglement)
    ph = 2.0 * X @ Z.T                                                              # single-qubit phases (n, 2^n)
    phi = 2.0 * (np.pi - X[:, pr[:, 0]]) * (np.pi - X[:, pr[:, 1]])                  # pair angles (n, n_pairs)
    ph = ph + phi @ XOR.T
    D = np.exp(1j * ph)
    psi = np.full((len(X), 2 ** n_qubits), 1.0 / np.sqrt(2 ** n_qubits), dtype=np.complex128)   # H|0>
    psi = psi * D
    for _ in range(reps - 1):
        psi = (psi @ H.T) * D
    return psi
