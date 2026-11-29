"""Every number quoted in this wiki that is *derived* (not copied from a source) is computed here.
Run from the wiki root:  python3 figures/verify_numbers.py     (needs numpy)"""
import json, math
import numpy as np


def hdr(t):
    print("\n" + "=" * 8, t)


hdr("A. Bits per weight and file sizes")
log3 = math.log2(3)
print(f"log2(3)                          = {log3:.4f} bits (information in one trit)")
print(f"ideal ternary + FP16 scale/128   = {log3 + 16/128:.4f} bpw   (whitepaper: 1.71)")
for name, nbytes in [("PQ2_0 (2 B scale + 32 B codes)", 34), ("PTQ1_0 (24 qs + 2 qh + 2 d)", 28), ("MLX 2-bit (scale+bias)", 36), ("Q1_0 g128 (2 B + 16 B)", 18)]:
    print(f"{name:34}= {nbytes} B / 128 w = {nbytes*8/128:.4f} bpw")
print(f"PTQ1_0 traffic vs PQ2_0          = {28/34:.4f} -> {100*(1-28/34):.1f}% less (whitepaper: 18%)")
print(f"5 trits/byte: 3^5 = {3**5} <= 256 -> {8/5:.2f} bits/trit (overhead {100*(8/5/log3-1):.2f}% over log2 3)")

hdr("B. Parameter accounting from the Qwen3.8-27B spec")
d, L, ffn, V = 5120, 64, 17408, 248320
n_lin, n_full = 48, 16
qk, v = 16 * 128, 48 * 128
lin = d * (2 * qk + v) + d * v + d * v + 2 * d * 48 + (2 * qk + v) * 4 + (48 + 48 + 128)
hq, hkv, hd = 24, 4, 256
full = d * (2 * hq * hd) + d * hkv * hd * 2 + hq * hd * d + 2 * hd
mlp = 3 * d * ffn
norms = d * (2 * L + 1)
blocks = n_lin * lin + n_full * full + L * mlp + norms
print(f"linear-attn layer {lin/1e6:7.2f} M x {n_lin}  = {n_lin*lin/1e9:6.3f} B")
print(f"full-attn  layer {full/1e6:7.2f} M x {n_full}  = {n_full*full/1e9:6.3f} B")
print(f"SwiGLU MLP       {mlp/1e6:7.2f} M x {L}  = {L*mlp/1e9:6.3f} B")
print(f"language blocks (incl. norms)           = {blocks/1e9:.3f} B   <- whitepaper Table 1: 24.35 B")
emb = 2 * V * d
print(f"embedding + lm_head (untied) 2*{V}*{d} = {emb/1e9:.3f} B   <- whitepaper: 2.54 B")
lm = blocks + emb
print(f"language model total = {lm/1e9:.3f} B ; FP16 size = {lm*2/1e9:.2f} GB   <- whitepaper: 53.80 GB")
print(f"+ vision 0.47 B -> total {(lm+0.47e9)/1e9:.2f} B   <- whitepaper: 27.36 B")
hp = 2 * (d * 48 * 48) + 10240 * 4 * 48 + (48 + 48 + 128) * 48 + d * (2 * L + 1) + 2 * 256 * 16
print(f"full-precision tensors (Table 2)        = {hp:,}  <- whitepaper: 26,238,464  share {100*hp/lm:.4f}% (WP: 0.0976%)")
for name, bpw_tern in [("true ternary", 16 / 128 + log3), ("PTQ1_0", 1.75), ("PQ2_0", 2.125)]:
    gb = ((lm - hp) * bpw_tern + hp * 16) / 8 / 1e9
    print(f"{name:13} per-tensor {bpw_tern:.4f} bpw -> file {gb:5.2f} GB, average {gb*8e9/lm:.3f} bpw over all LM weights")
ternary_share = (lm - hp) / lm
print(f"ternary-quantized share of LM parameters = {100*ternary_share:.3f}%")

hdr("C. KV cache and recurrent state")
per_tok = n_full * 2 * hkv * hd * 2
print(f"KV cache per token, FP16: {n_full} layers x 2 x {hkv}x{hd} x 2 B = {per_tok} B = {per_tok/1024:.0f} KiB (model card: 64 KiB)")
for ctx in (8192, 100_000, 262_144):
    print(f"  ctx {ctx:>7}: FP16 {ctx*per_tok/2**30:6.2f} GiB | Q4_0 (4.5 bpw) {ctx*per_tok*4.5/16/2**30:6.2f} GiB | if all 64 layers were full attention {ctx*per_tok*4/2**30:7.2f} GiB")
print(f"Q4_0 per token = {per_tok*4.5/16/1024:.1f} KiB (demo: ~18 KiB); reduction x{16/4.5:.2f} (demo: ~3.5x)")
state = n_lin * 48 * 128 * 128
print(f"recurrent state: {n_lin} layers x 48 V-heads x 128x128 = {state/1e6:.1f} M values = {state*2/2**20:.0f} MiB (fp16) / {state*4/2**20:.0f} MiB (fp32), independent of context")

hdr("D. Memory-bandwidth roofline (batch-1 decode: tok/s ~ BW / bytes per token)")
for name, tps, gb in [("M5 Pro, PQ2_0 (whitepaper)", 27.7, 7.25), ("RTX 5090, PQ2_0", 142.5, 7.25), ("GH runner Xeon 6975P-C (ours)", 1.12, 7.206),
                      ("GH runner EPYC 7763 (ours)", 1.42, 7.206), ("GH runner EPYC 9V74 (ours)", 1.62, 7.206), ("GH runner EPYC 9V45 (ours)", 3.10, 7.206)]:
    print(f"{name:42} {tps:6.2f} tok/s x {gb} GB = {tps*gb:7.1f} GB/s effective weight traffic")
print(f"FP16 27B on a 201 GB/s machine : <= {201/53.8:.1f} tok/s ; ternary PQ2_0: <= {201/7.25:.1f} tok/s (measured 27.7)")

hdr("E. Intelligence density  ID = -log2(1-avg/100) / GB")
for n, avg, gb in [("Ternary Bonsai 2 27B", 83.9, 5.93), ("Qwen3.8-27B IQ2_XXS", 75.2, 7.3), ("Qwen3.8-27B FP16", 85.4, 53.80)]:
    print(f"{n:24} Pe={1-avg/100:.3f}  -log2 Pe={-math.log2(1-avg/100):.3f}  ID={-math.log2(1-avg/100)/gb:.3f}")
print(f"retention 83.9/85.4 = {83.9/85.4:.4f} ; medium effort 79.3/82.6 = {79.3/82.6:.4f}")

hdr("F. Hadamard, FWHT and folding")


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def fwht(x):
    x = x.copy()
    h = 1
    while h < len(x):
        for i in range(0, len(x), 2 * h):
            a, b = x[i:i + h].copy(), x[i + h:i + 2 * h].copy()
            x[i:i + h], x[i + h:i + 2 * h] = a + b, a - b
        h *= 2
    return x


n = 1024
H = hadamard(n)
print("H H^T = n I :", np.allclose(H @ H.T, n * np.eye(n)))
x = np.random.default_rng(0).standard_normal(n)
print("FWHT equals dense H x :", np.allclose(fwht(x), H @ x))
print(f"cost n=1024: dense {n*n:,} mult-adds ; FWHT {n*int(math.log2(n)):,} add/sub, 0 multiplications")
rng = np.random.default_rng(1)
S = rng.choice([-1.0, 1.0], n)
R = (H * S) / math.sqrt(n)
print("R orthogonal :", np.allclose(R @ R.T, np.eye(n)), "| norm preserved :", np.isclose(np.linalg.norm(R @ x), np.linalg.norm(x)))
W = rng.standard_normal((64, n))
y1 = W @ x
y2 = (W @ R.T) @ (R @ x)
print(f"folding  W x == (W R^T)(R x) : max abs diff {np.abs(y1-y2).max():.2e}")
print("(rotated weights times UNrotated activations is wrong: rel. error", f"{np.linalg.norm((W@R.T)@x - y1)/np.linalg.norm(y1):.2f})")

hdr("G. Outliers: ternary error before vs after rotation (group size 128, best-case per-group ternary quantizer)")


def tern_group(w):
    a = np.sort(np.abs(w))[::-1]
    c = np.cumsum(a)
    k = np.arange(1, len(w) + 1)
    j = int(np.argmax(c ** 2 / k))
    s = c[j] / (j + 1)
    t = np.zeros_like(w)
    idx = np.argsort(-np.abs(w))[:j + 1]
    t[idx] = np.sign(w[idx])
    return s * t


def rel_err(blocks):
    e = nrm = 0.0
    for b in blocks:
        q = np.concatenate([tern_group(b[i:i + 128]) for i in range(0, len(b), 128)])
        e += np.sum((b - q) ** 2)
        nrm += np.sum(b ** 2)
    return math.sqrt(e / nrm)


def make(rng, n_out, kind):
    w = rng.standard_normal(n) * 0.1 if kind == "gauss" else rng.laplace(size=n) * 0.07
    if n_out:
        w[rng.choice(n, n_out, replace=False)] = rng.choice([-1, 1], n_out) * rng.uniform(5, 9, n_out)
    return w


rng = np.random.default_rng(7)
for kind in ("gauss", "laplace"):
    for n_out in (0, 1, 4, 16):
        B = [make(rng, n_out, kind) for _ in range(200)]
        Rr = [R @ b for b in B]
        mx = lambda X: np.mean([np.max(np.abs(b)) / np.sqrt(np.mean(b ** 2)) for b in X])
        print(f"{kind:8} outliers/1024={n_out:2d}: rel.err raw {rel_err(B)*100:5.1f}% -> rotated {rel_err(Rr)*100:5.1f}% | max/RMS {mx(B):5.1f} -> {mx(Rr):4.1f}")
b = np.full(1024, 0.1)
b[0] = 8.42
print(f"article-style example: max/RMS {np.max(np.abs(b))/np.sqrt(np.mean(b**2)):.1f} -> after rotation {np.max(np.abs(R@b))/np.sqrt(np.mean((R@b)**2)):.2f}; peak {np.max(np.abs(R@b)):.2f}; norm {np.linalg.norm(b):.2f}->{np.linalg.norm(R@b):.2f}")

hdr("H. Entropy of the ternary code (room for lossless entropy coding)")
from math import erf, sqrt, exp, pi

Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))
best = None
for t in np.linspace(0.05, 1.5, 291):
    p0 = Phi(t) - Phi(-t)
    p1 = (1 - p0) / 2
    H0 = -sum(p * math.log2(p) for p in (p0, p1, p1) if p > 0)
    tail = 2 * (1 - Phi(t))
    m = (2 * exp(-t * t / 2) / sqrt(2 * pi)) / tail
    mse = 1 - tail * m * m
    if best is None or mse < best[0]:
        best = (mse, t, p0, H0)
mse, t, p0, H0 = best
print(f"Gaussian N(0,1) optimal ternary quantizer: threshold {t:.2f} sigma, P(0)={p0:.3f}, MSE={mse:.4f} (SQNR {10*math.log10(1/mse):.2f} dB), code entropy {H0:.3f} bits (vs {log3:.3f} fixed-length)")
print(f"entropy-coded ternary would be ~{H0+16/128:.3f} bpw instead of {log3+16/128:.3f} (-{100*(1-(H0+16/128)/(log3+16/128)):.1f}%) -- a MODEL of Gaussian weights, not a measurement of Bonsai")
print("reference: Lloyd-Max 4-level Gaussian MSE = 0.1175 (9.30 dB); 8-level 0.0345 (14.62 dB)")

hdr("I. Our evaluation statistics (Wilson 95% intervals, from data/results_rows.json)")
rows = json.load(open("data/results_rows.json"))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


graded = ("passed", "failed", "truncated", "timeout")


def stat(rs):
    g = [r for r in rs if r["status"] in graded]
    return sum(r["status"] == "passed" for r in g), len(g)


k, n_ = stat(rows)
lo, hi = wilson(k, n_)
print(f"overall {k}/{n_} = {100*k/n_:.1f}%  95% CI [{100*lo:.1f}, {100*hi:.1f}]")
nostress = [r for r in rows if r["suite"] != "stress"]
k2, n2 = stat(nostress)
lo, hi = wilson(k2, n2)
print(f"model suites only (no stress) {k2}/{n2} = {100*k2/n2:.1f}%  [{100*lo:.1f}, {100*hi:.1f}]")
for s in sorted({r['suite'] for r in rows}):
    k, n_ = stat([r for r in rows if r['suite'] == s])
    if n_:
        lo, hi = wilson(k, n_)
        print(f"  {s:13} {k:3}/{n_:3} = {100*k/n_:5.1f}%  [{100*lo:5.1f}, {100*hi:5.1f}]")
adj = k2 + 2
lo, hi = wilson(adj, n2)
print(f"after fixing the 2 grader false negatives (adv-03, safety-08): {adj}/{n2} = {100*adj/n2:.1f}% [{100*lo:.1f}, {100*hi:.1f}]")
p = 0.9
for half in (0.05, 0.03, 0.02, 0.01):
    print(f"tests needed for +/-{half*100:.0f} pt half-width at p=0.9: {math.ceil(1.96**2*p*(1-p)/half**2)}")
chat = [r for r in rows if r['kind'] != 'proc' and r.get('latency_s')]
avg = sum(r['latency_s'] for r in chat) / len(chat)
print(f"mean cost per chat/agent test: {avg:.0f} s on the runner -> 860 tests = {860*avg/3600:.1f} serial hours; with 14 parallel jobs ~{860*avg/3600/14:.1f} h wall")

hdr("J. Energy, rate-distortion headroom, speculative decoding, capacity and CI limits")
for nme, mwh, tps in [("RTX 5090 PQ2_0", 0.582, 142.5), ("L4 PQ2_0", 0.629, 29.7)]:
    print(f"{nme}: implied board power = {mwh}e-3 Wh/token x 3600 x {tps} tok/s = {mwh*3.6*tps:.0f} W")
print(f"M5 Pro: 32.8 W / 27.0 tok/s = {32.8/27.0:.2f} J/token = {32.8/27.0/3.6:.3f} mWh/token")
Dgauss = lambda R: 2 ** (-2 * R)
print(f"Shannon D(R)=2^-2R for Gaussian: at ternary entropy 1.537 bits -> D={Dgauss(1.537):.3f} (ternary scalar MSE 0.190, gap {10*math.log10(0.190/Dgauss(1.537)):.1f} dB)")
print(f"rate needed to reach MSE 0.190 at the Shannon bound: {0.5*math.log2(1/0.190):.3f} bits (vs 1.537 entropy-coded ternary): potential saving {100*(1-0.5*math.log2(1/0.190)/1.537):.0f}% of code bits, in principle")
print(f"max params that fit: RAM-budget x 8 / bpw  (1.76 bpw):")
for ram, resv in [(8, 3), (16, 4), (32, 6), (64, 8)]:
    print(f"   {ram:3d} GB RAM, {resv} GB reserved for OS+KV+activations -> {(ram-resv)*8/1.76:5.1f} B params (ternary) | {(ram-resv)*8/4.5:5.1f} B (Q4) | {(ram-resv)*8/16:5.1f} B (FP16)")
print("speculative decoding expected speedup S = (1-a^(g+1)) / ((1-a)(g*c+1)), a=acceptance, g=draft length, c=draft cost ratio")
for a in (0.6, 0.7, 0.8, 0.9):
    for gam, c in ((4, 0.1), (8, 0.1)):
        print(f"   a={a} gamma={gam} c={c}: x{(1-a**(gam+1))/((1-a)*(gam*c+1)):.2f}")
print(f"tokens a GitHub job (6 h) can decode at 1.12 tok/s: {6*3600*1.12:,.0f}; an 81,920-token budget needs {81920/1.12/3600:.1f} h at 1.12 tok/s, {81920/3.10/3600:.1f} h at 3.10 tok/s")
