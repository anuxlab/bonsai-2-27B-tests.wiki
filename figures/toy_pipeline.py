"""A step-by-step TOY of the Bonsai-style pipeline on one synthetic linear layer.
NOT PrismML's method (their ternary assignment is unpublished) - an illustrative open re-implementation of the
published ingredients: block-Hadamard rotation (n=1024), ternary codes with one FP16 scale per 128 weights, packing.
Prints output error ||(W - W_hat) x|| / ||W x|| for three synthetic situations."""
import math
import numpy as np

n_blk, g = 1024, 128


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


rng = np.random.default_rng(0)
S = rng.choice([-1.0, 1.0], n_blk)
R = hadamard(n_blk) * S / math.sqrt(n_blk)          # R = H S / sqrt(n)   (orthogonal)


def rotate_cols(W):                                    # apply R to every 1024-wide block of the input dimension
    return np.concatenate([W[:, i:i + n_blk] @ R.T for i in range(0, W.shape[1], n_blk)], axis=1)


def rotate_vec(X):                                     # online step done by the runtime: x -> R x per block
    return np.concatenate([R @ X[i:i + n_blk] for i in range(0, X.shape[0], n_blk)], axis=0)


def tern_absmean(w):                                   # BitNet-b1.58 style group quantizer
    s = np.mean(np.abs(w)) + 1e-12
    return s * np.clip(np.round(w / s), -1, 1)


def tern_oracle(w):                                    # best (threshold, scale) per group
    a = np.sort(np.abs(w))[::-1]; c = np.cumsum(a); k = np.arange(1, len(w) + 1); j = int(np.argmax(c ** 2 / k)); s = c[j] / (j + 1)
    t = np.zeros_like(w); idx = np.argsort(-np.abs(w))[:j + 1]; t[idx] = np.sign(w[idx]); return s * t


def quantize(W, q):                                    # groups of 128 along each row
    out = np.empty_like(W)
    for r in range(W.shape[0]):
        for c in range(0, W.shape[1], g):
            out[r, c:c + g] = q(W[r, c:c + g])
    return out


def scenario(name, W, X):
    ref = W @ X
    res = {}
    for qn, q in (("absmean", tern_absmean), ("oracle", tern_oracle)):
        res[qn + " raw"] = np.linalg.norm(quantize(W, q) @ X - ref) / np.linalg.norm(ref)
        Wq = quantize(rotate_cols(W), q)                 # stored: ternary in the rotated basis
        res[qn + " rotated"] = np.linalg.norm(Wq @ rotate_vec(X) - ref) / np.linalg.norm(ref)   # runtime: rotate x, then multiply
    # the classic mistake: use the rotated ternary weights with UNrotated activations
    res["rotated weights, UNrotated x (bug)"] = np.linalg.norm(quantize(rotate_cols(W), tern_absmean) @ X - ref) / np.linalg.norm(ref)
    print(f"\n{name}")
    for k, v in res.items():
        print(f"   {k:38} output error {100*v:6.1f}%")


rows, cols, N = 128, 2048, 64
W0 = rng.standard_normal((rows, cols)) * 0.02
X0 = rng.standard_normal((cols, N))
scenario("S1  Gaussian weights, Gaussian activations (no outliers)", W0, X0)
W1 = W0.copy(); idx = rng.choice(W1.size, W1.size // 800, replace=False); W1.flat[idx] *= 40
scenario("S2  weights with sparse large outliers (1 in 800 entries x40)", W1, X0)
X2 = X0.copy(); X2[rng.choice(cols, 4, replace=False)] *= 30
scenario("S3  Gaussian weights, activations with 4 'massive' channels (x30)", W0, X2)
W3 = W1.copy()
scenario("S4  both: weight outliers + massive activation channels", W3, X2)

print("\nPacked sizes for this layer (", rows * cols, "weights ):")
nb = rows * cols / 128
for name, b in (("PQ2_0", 34), ("PTQ1_0", 28), ("FP16", 256)):
    print(f"  {name:7} {nb*b/1024:8.1f} KiB   ({b*8/128:.3f} bpw)")
