"""Why does the article's outlier example (93% -> 38%) not appear in the 'total energy' metric?
We compare three quantizer rules and two error metrics on one 1024-wide block (8 groups of 128) with a single outlier."""
import math, numpy as np
exec(open("figures/verify_numbers.py").read().split('hdr("G.')[0].split('hdr("F.')[1].split("\n", 1)[1]) if False else None

def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n: H = np.block([[H, H], [H, -H]])
    return H
n = 1024; rng = np.random.default_rng(1); S = rng.choice([-1., 1.], n); R = hadamard(n) * S / math.sqrt(n)

def q_absmax(w):   # shared scale = max|w|, codes round(w/s) in {-1,0,1}
    s = np.max(np.abs(w)); return s * np.clip(np.round(w / s), -1, 1)
def q_absmean(w):  # BitNet-b1.58 style: s = mean|w|
    s = np.mean(np.abs(w)); return s * np.clip(np.round(w / s), -1, 1)
def q_optimal(w):  # best threshold per group (oracle)
    a = np.sort(np.abs(w))[::-1]; c = np.cumsum(a); k = np.arange(1, len(w)+1); j = int(np.argmax(c**2/k)); s = c[j]/(j+1)
    t = np.zeros_like(w); idx = np.argsort(-np.abs(w))[:j+1]; t[idx] = np.sign(w[idx]); return s * t
def grouped(q, w): return np.concatenate([q(w[i:i+128]) for i in range(0, len(w), 128)])

def trial(q, rotate, seed, bulk_sigma=0.1, outlier=8.42):
    r = np.random.default_rng(seed); w = r.standard_normal(n) * bulk_sigma; pos = int(r.integers(n)); w[pos] = outlier
    wq = (R.T @ grouped(q, R @ w)) if rotate else grouped(q, w)
    mask = np.ones(n, bool); mask[pos] = False
    total = np.linalg.norm(w - wq) / np.linalg.norm(w)
    bulk = np.linalg.norm((w - wq)[mask]) / np.linalg.norm(w[mask])
    return total, bulk
print(f"{'quantizer':10} {'metric':22} {'raw':>7} {'rotated':>8}")
for name, q in (("absmax", q_absmax), ("absmean", q_absmean), ("optimal", q_optimal)):
    for mi, mname in ((0, "total-energy error"), (1, "bulk-only error")):
        raw = np.mean([trial(q, False, s)[mi] for s in range(200)]); rot = np.mean([trial(q, True, s)[mi] for s in range(200)])
        print(f"{name:10} {mname:22} {100*raw:6.1f}% {100*rot:7.1f}%")


# --- the article's setup: 4 outliers per 1024-block, 200 blocks, outlier magnitude 8.42, bulk sigma 0.1 ---
print("\nfour outliers per block (article's toy setup):")
def trial4(q, rotate, seed, n_out=4):
    r = np.random.default_rng(seed); w = r.standard_normal(n) * 0.1; pos = r.choice(n, n_out, replace=False); w[pos] = r.choice([-1, 1], n_out) * 8.42
    wq = (R.T @ grouped(q, R @ w)) if rotate else grouped(q, w)
    return np.linalg.norm(w - wq) / np.linalg.norm(w)
for name, q in (("absmean", q_absmean), ("absmax", q_absmax), ("optimal", q_optimal)):
    print(f"{name:10} raw {100*np.mean([trial4(q, False, s) for s in range(200)]):5.1f}%  rotated {100*np.mean([trial4(q, True, s) for s in range(200)]):5.1f}%")
