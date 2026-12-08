"""Fast NumPy statevector == Qiskit ZZFeatureMap (linear and full entanglement, several bandwidths)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.quantum_kernels import feature_map, statevectors, bloch_vectors
from src.fast_qkernel import statevectors_fast


def test_equal():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(40, 8))
    for ent in ("linear", "full"):
        for lam in (0.02, 0.2, 1.0):
            a = statevectors(X, feature_map(8, 2, ent), lam)
            b = statevectors_fast(X, 8, 2, ent, lam)
            err = np.abs(a - b).max()
            assert err < 1e-12, (ent, lam, err)
            assert np.abs(bloch_vectors(a) - bloch_vectors(b)).max() < 1e-12


if __name__ == "__main__":
    test_equal()
    print("fast statevector == Qiskit (max |diff| < 1e-12) for linear/full entanglement, lambda in {0.02, 0.2, 1}")
