"""statevectors_product == a Qiskit circuit (H, P(2x_i), reps = 2, no entangling gate) to 1e-12, and the fidelity kernel factorises over qubits."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from src.product_qkernel import statevectors_product

rng = np.random.default_rng(3)
X = rng.uniform(0, np.pi, size=(12, 8))
worst = 0.0
for bw in (0.05, 0.5, 1.0):
    ours = statevectors_product(X, 8, 2, bw)
    for i, x in enumerate(X):
        qc = QuantumCircuit(8)
        for _ in range(2):
            qc.h(range(8))
            for q in range(8):
                qc.p(2 * bw * x[q], q)
        ref = Statevector(qc).data
        worst = max(worst, float(np.abs(ours[i] - ref).max()))
print(f"max |difference| to Qiskit: {worst:.2e}")
assert worst < 1e-12
# factorisation: |<psi(x)|psi(y)>|^2 = prod_q |<psi_q(x_q)|psi_q(y_q)>|^2, with psi_q = P(2x) H P(2x) H |0> on one qubit
def one(x):
    qc = QuantumCircuit(1)
    for _ in range(2):
        qc.h(0)
        qc.p(2 * x, 0)
    return Statevector(qc).data
S = statevectors_product(X[:2], 8, 2, 1.0)
k = abs(np.vdot(S[0], S[1])) ** 2
kf = np.prod([abs(np.vdot(one(X[0, q]), one(X[1, q]))) ** 2 for q in range(8)])
print(f"fidelity {k:.12f}  product of single-qubit fidelities {kf:.12f}")
assert abs(k - kf) < 1e-12
print("OK")
