"""Variational quantum classifier (VQC) used as the closest-competitor baseline.

Design follows the quantum head of Q-MALDetect (El Maouaki et al., arXiv:2610.26240, preprint):
strongly-entangling layers of general single-qubit rotations Rot(phi, theta, omega) followed by a ring of
CNOTs, Pauli-Z read-out on every qubit, a linear layer and a sigmoid, trained with Adam on binary cross-entropy.
Differences, chosen so that the comparison with the QSVMs is matched:
  * input is the SAME 8-D pca8 vector in [0, pi] that the quantum kernels and the matched RBF-SVM use,
    angle-encoded with RY(x_i) on qubit i (Q-MALDetect: CNN front-end on 224x224 x86-64 byte images);
  * 8 qubits instead of 4; number of layers and learning rate are tuned by the same inner 3-fold CV
    on balanced accuracy that every other model uses;
  * class-weighted loss (balanced), as class_weight='balanced' for the SVMs.
Exact statevector simulation in NumPy; gradients by reverse-mode autodiff (autograd).
"""
import autograd.numpy as anp
import numpy as np
from autograd import grad

NQ = 8
DIM = 2 ** NQ


def _encode(X):
    """Product state of RY(x_i)|0> on every qubit; qubit 0 is the most significant bit. X: (N, 8) in [0, pi]."""
    c, s = np.cos(X / 2.0), np.sin(X / 2.0)
    psi = np.ones((X.shape[0], 1))
    for q in range(NQ):
        psi = np.einsum("na,nb->nab", psi, np.stack([c[:, q], s[:, q]], 1)).reshape(X.shape[0], -1)
    return psi.astype(np.complex128)


def _cnot_perm(ctrl, tgt):
    idx = np.arange(DIM)
    bits_c = (idx >> (NQ - 1 - ctrl)) & 1
    return np.where(bits_c == 1, idx ^ (1 << (NQ - 1 - tgt)), idx)


RING = [_cnot_perm(q, (q + 1) % NQ) for q in range(NQ)]
ZSIGN = np.array([[1.0 - 2.0 * ((i >> (NQ - 1 - q)) & 1) for q in range(NQ)] for i in range(DIM)])  # (256, 8)


def _rot(phi, theta, omega):
    """Rot = RZ(omega) RY(theta) RZ(phi) as a 2x2 complex matrix (autograd-friendly)."""
    c, s = anp.cos(theta / 2), anp.sin(theta / 2)
    e = lambda a: anp.cos(a) + 1j * anp.sin(a)
    m00 = e(-(phi + omega) / 2) * c
    m01 = -e((phi - omega) / 2) * s
    m10 = e(-(phi - omega) / 2) * s
    m11 = e((phi + omega) / 2) * c
    return anp.stack([anp.stack([m00, m01]), anp.stack([m10, m11])])


def _apply1(psi, U, q):
    n = psi.shape[0]
    t = anp.reshape(psi, (n, 2 ** q, 2, 2 ** (NQ - 1 - q)))
    t = anp.einsum("ab,nibj->niaj", U, t)
    return anp.reshape(t, (n, DIM))


def expectations(theta_q, psi0):
    """theta_q: (L, 8, 3). Returns <Z_q> for every sample: (N, 8)."""
    psi = psi0
    for layer in range(theta_q.shape[0]):
        for q in range(NQ):
            psi = _apply1(psi, _rot(theta_q[layer, q, 0], theta_q[layer, q, 1], theta_q[layer, q, 2]), q)
        for p in RING:
            psi = psi[:, p]
    prob = anp.real(psi * anp.conj(psi))
    return anp.dot(prob, ZSIGN)


class VQC:
    def __init__(self, layers=2, lr=0.01, epochs=10, batch=32, seed=42):
        self.L, self.lr, self.epochs, self.batch, self.seed = layers, lr, epochs, batch, seed

    def _unpack(self, w):
        k = self.L * NQ * 3
        return anp.reshape(w[:k], (self.L, NQ, 3)), w[k:k + NQ], w[k + NQ]

    def _logit(self, w, psi0):
        th, a, b = self._unpack(w)
        return anp.dot(expectations(th, psi0), a) + b

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y, float)
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        cw = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))      # 'balanced' class weights
        psi_all = _encode(X)
        w = np.concatenate([rng.uniform(0, 2 * np.pi, self.L * NQ * 3), rng.normal(0, 0.1, NQ), [0.0]])

        def loss(w, psi0, yb, cb):
            z = self._logit(w, psi0)
            return anp.mean(cb * (anp.logaddexp(0, z) - yb * z))             # BCE with logits

        g = grad(loss)
        m, v, t = np.zeros_like(w), np.zeros_like(w), 0
        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            for i in range(0, len(y), self.batch):
                j = order[i:i + self.batch]
                t += 1
                gr = g(w, psi_all[j], y[j], cw[j])
                m = 0.9 * m + 0.1 * gr
                v = 0.999 * v + 0.001 * gr ** 2
                w = w - self.lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        self.w_ = w
        return self

    def decision_function(self, X, chunk=4096):
        out = [self._logit(self.w_, _encode(X[i:i + chunk])) for i in range(0, len(X), chunk)]
        return np.concatenate(out)

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
