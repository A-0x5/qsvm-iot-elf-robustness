"""Quantum kernels for the QSVM (exact statevector simulation, Qiskit 2.6).

x (8-D, in [0, pi])  --λ-->  U(x) = ZZFeatureMap  -->  |psi(x)>  -->  fidelity / projected kernel
"""
import numpy as np
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector


def feature_map(n_qubits=8, reps=2, entanglement="linear"):
    # Per rep: H on all qubits -> P(2 x_i) -> for each pair: CNOT, P(2 (pi-x_i)(pi-x_j)), CNOT
    return zz_feature_map(feature_dimension=n_qubits, reps=reps, entanglement=entanglement)


def statevectors(X, fmap, bandwidth=1.0):
    """|psi(λx)> for every row of X  ->  complex array (n_samples, 2**n_qubits)."""
    return np.array([Statevector(fmap.assign_parameters(bandwidth * x)).data for x in X])


def fidelity_kernel(Sa, Sb):
    """K[i, j] = |<psi(b_j) | psi(a_i)>|^2"""
    return np.abs(Sa @ Sb.conj().T) ** 2


def bloch_vectors(S, n_qubits=8):
    """Single-qubit reduced density matrices -> Bloch vectors (<X>, <Y>, <Z>) per qubit: (n, 3*n_qubits)."""
    n = len(S)
    T = S.reshape((n,) + (2,) * n_qubits)
    out = np.empty((n, 3 * n_qubits))
    for q in range(n_qubits):
        ax = 1 + (n_qubits - 1 - q)                       # Qiskit is little-endian
        M = np.moveaxis(T, ax, 1).reshape(n, 2, -1)
        rho = np.einsum("nak,nbk->nab", M, M.conj())      # rho_q = Tr_{others} |psi><psi|
        out[:, 3 * q] = 2 * rho[:, 0, 1].real             # <X>
        out[:, 3 * q + 1] = -2 * rho[:, 0, 1].imag        # <Y>
        out[:, 3 * q + 2] = (rho[:, 0, 0] - rho[:, 1, 1]).real   # <Z>
    return out


def projected_kernel(Ba, Bb, gamma):
    """Huang et al. (2021): k = exp(-gamma * sum_q ||rho_q(x) - rho_q(x')||_F^2),
    with ||rho - rho'||_F^2 = 0.5 * ||r - r'||^2 for Bloch vectors r."""
    sq = (Ba ** 2).sum(1)[:, None] + (Bb ** 2).sum(1)[None, :] - 2 * Ba @ Bb.T
    return np.exp(-gamma * 0.5 * np.maximum(sq, 0.0))
