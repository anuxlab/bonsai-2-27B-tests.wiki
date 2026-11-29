"""Regenerates every PNG in images/.  Run from the wiki root:  python3 figures/make_figures.py"""
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
C = {"blue": "#2f6fdf", "green": "#2a9d5c", "red": "#d1495b", "orange": "#e08a1e", "gray": "#7a8190", "purple": "#7b5ea7"}
OUT = "images/"
rows = json.load(open("data/results_rows.json"))

# ---------------------------------------------------------------- 1. bits per weight
fmts = [("FP16", 16, "gray"), ("Q4_0 (KV / 4-bit)", 4.5, "gray"), ("MLX 2-bit", 2.25, "blue"), ("PQ2_0", 2.125, "blue"), ("PTQ1_0", 1.75, "green"),
        ("ideal ternary\n(log2 3 + 16/128)", 1.71, "green"), ("Q1_0 (1-bit)", 1.125, "purple")]
fig, ax = plt.subplots(figsize=(8.2, 3.8))
b = ax.barh([f[0] for f in fmts][::-1], [f[1] for f in fmts][::-1], color=[C[f[2]] for f in fmts][::-1])
for rect, f in zip(b, fmts[::-1]):
    ax.text(rect.get_width() + .15, rect.get_y() + rect.get_height() / 2, f"{f[1]:.3f} bpw  ->  {26.896 * f[1] / 8:.1f} GB", va="center", fontsize=9)
ax.set_xlim(0, 21); ax.set_xlabel("bits per weight (effective, incl. group scales)"); ax.set_title("Storage cost of the 26.9 B language-model weights")
plt.tight_layout(); plt.savefig(OUT + "fig_bits_per_weight.png"); plt.close()

# ---------------------------------------------------------------- 2. Hadamard + outlier rotation
def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H

n = 1024; rng = np.random.default_rng(1); S = rng.choice([-1., 1.], n); R = hadamard(n) * S / math.sqrt(n)
w = np.random.default_rng(3).standard_normal(n) * 0.1; w[137] = 8.42; wr = R @ w
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1.4, 1.4]})
axs[0].imshow(hadamard(16), cmap="RdBu", vmin=-1, vmax=1); axs[0].set_title("Sylvester Hadamard $H_{16}$ (+1 / -1)"); axs[0].grid(False); axs[0].set_xticks([]); axs[0].set_yticks([])
axs[1].plot(w, lw=.8, color=C["red"]); axs[1].set_title("one block (1024 weights): raw\nmax / RMS = %.1f" % (np.max(abs(w)) / np.sqrt(np.mean(w ** 2)))); axs[1].set_ylim(-1.2, 8.8); axs[1].set_xlabel("coordinate")
axs[2].plot(wr, lw=.8, color=C["green"]); axs[2].set_title("after rotation $R=HS/\\sqrt{n}$\nmax / RMS = %.1f (peak %.2f)" % (np.max(abs(wr)) / np.sqrt(np.mean(wr ** 2)), np.max(abs(wr)))); axs[2].set_ylim(-1.2, 8.8); axs[2].set_xlabel("coordinate")
plt.tight_layout(); plt.savefig(OUT + "fig_hadamard_outlier.png"); plt.close()

# ---------------------------------------------------------------- 3. quantizer x rotation experiment (numbers from figures/outlier_experiment.py)
labels = ["absmax\nscale", "absmean scale\n+ clip (BitNet-style)", "oracle threshold\nper group"]
raw, rot = [28.3, 93.6, 19.0], [67.4, 30.9, 30.2]
x = np.arange(3); fig, ax = plt.subplots(figsize=(7.6, 3.8))
ax.bar(x - .18, raw, .36, label="no rotation", color=C["red"]); ax.bar(x + .18, rot, .36, label="Hadamard rotation first", color=C["green"])
for i in range(3):
    ax.text(i - .18, raw[i] + 2, f"{raw[i]:.0f}%", ha="center"); ax.text(i + .18, rot[i] + 2, f"{rot[i]:.0f}%", ha="center")
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("relative weight error  ||w - w_q|| / ||w||  (%)"); ax.set_ylim(0, 108)
ax.set_title("Rotation helps only if the quantizer would otherwise clip the outlier\n(1024-block, one outlier of 8.4 vs bulk sigma 0.1; 200 trials)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT + "fig_rotation_vs_quantizer.png"); plt.close()

# ---------------------------------------------------------------- 4. KV cache growth
ctx = np.linspace(0, 262144, 200); per = 65536
fig, ax = plt.subplots(figsize=(7.6, 4))
ax.plot(ctx / 1024, ctx * per * 4 / 2 ** 30, color=C["red"], label="all 64 layers full attention (hypothetical), FP16")
ax.plot(ctx / 1024, ctx * per / 2 ** 30, color=C["orange"], label="Qwen3.8 hybrid (16 of 64 layers), FP16")
ax.plot(ctx / 1024, ctx * per * 4.5 / 16 / 2 ** 30, color=C["green"], label="hybrid + 4-bit KV (Q4_0)")
ax.axhline(7.2, color=C["gray"], ls="--"); ax.text(3, 8.6, "weights alone: PQ2_0 = 7.2 GB", color=C["gray"], fontsize=9)
ax.set_xlabel("context length (K tokens)"); ax.set_ylabel("KV cache (GiB)"); ax.set_title("KV-cache memory vs context"); ax.legend(frameon=False, fontsize=8.5)
plt.tight_layout(); plt.savefig(OUT + "fig_kv_cache.png"); plt.close()

# ---------------------------------------------------------------- 5. roofline
bw = np.logspace(0.7, 3.2, 100)
fig, ax = plt.subplots(figsize=(7.8, 4.3))
for name, gb, col in [("FP16 (53.8 GB)", 53.8, C["gray"]), ("4-bit (~15 GB)", 15.1, C["orange"]), ("PQ2_0 (7.2 GB)", 7.2, C["blue"]), ("PTQ1_0 (5.9 GB)", 5.93, C["green"])]:
    ax.plot(bw, bw / gb, color=col, label=name)
pts = [("GH runner (Xeon)", 8.1, 1.12), ("GH runner (EPYC 9V45)", 22.3, 3.10), ("M5 Pro", 201, 27.7), ("RTX 5090", 1033, 142.5)]
for nme, b_, t in pts:
    ax.scatter([b_], [t], color="black", zorder=5); ax.annotate(nme, (b_, t), textcoords="offset points", xytext=(6, -12), fontsize=8.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("effective weight-read bandwidth (GB/s)"); ax.set_ylabel("decode tokens / s (batch 1)")
ax.set_title("Decode is bandwidth-bound: tok/s = bandwidth / bytes per token\n(points = measured PQ2_0 results, placed at bandwidth = tok/s x 7.2 GB)"); ax.legend(frameon=False, fontsize=8.5)
plt.tight_layout(); plt.savefig(OUT + "fig_roofline.png"); plt.close()

# ---------------------------------------------------------------- 6. results by suite with Wilson CI
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - a) / d, (c + a) / d
graded = ("passed", "failed", "truncated", "timeout"); suites = []
for s in ["basic", "consistency", "vision", "long_context", "thinking", "agentic", "advanced", "coding", "stress", "safety"]:
    g = [r for r in rows if r["suite"] == s and r["status"] in graded]; k = sum(r["status"] == "passed" for r in g); lo, hi = wilson(k, len(g)); suites.append((s, k, len(g), lo, hi))
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ys = np.arange(len(suites))[::-1]
for y, (s, k, n_, lo, hi) in zip(ys, suites):
    ax.barh(y, 100 * k / n_, color=C["green"] if k / n_ >= .9 else C["orange"] if k / n_ >= .75 else C["red"], alpha=.85)
    ax.plot([100 * lo, 100 * hi], [y, y], color="black", lw=1.4); ax.text(101.5, y, f"{k}/{n_}", va="center", fontsize=9)
ax.set_yticks(ys); ax.set_yticklabels([s[0] for s in suites]); ax.set_xlim(0, 112); ax.set_xlabel("accuracy % (bar) with 95% Wilson interval (whisker)")
ax.set_title("Accuracy by suite - small suites have wide intervals"); plt.tight_layout(); plt.savefig(OUT + "fig_results_by_suite.png"); plt.close()

# ---------------------------------------------------------------- 7. failure taxonomy
cats = [("budget exhausted (finish_reason=length)", 9, C["orange"]), ("genuine model error", 2, C["red"]), ("grader false negative (our bug)", 2, C["purple"]),
        ("test-design flaw (our bug)", 1, C["purple"]), ("server behaviour finding (HTTP 500)", 1, C["blue"])]
fig, ax = plt.subplots(figsize=(7.6, 3.2)); ax.barh([c[0] for c in cats][::-1], [c[1] for c in cats][::-1], color=[c[2] for c in cats][::-1])
for i, c in enumerate(cats[::-1]):
    ax.text(c[1] + .12, i, str(c[1]), va="center")
ax.set_xlabel("number of the 15 non-passing executions"); ax.set_title("Why 15 of 167 executions did not pass"); plt.tight_layout(); plt.savefig(OUT + "fig_failure_taxonomy.png"); plt.close()

# ---------------------------------------------------------------- 8. decode speed by CPU
cpus = [("Xeon 6975P-C", 1.12, 8.1), ("EPYC 7763", 1.42, 10.2), ("EPYC 9V74", 1.62, 11.7), ("EPYC 9V45", 3.10, 22.3)]
fig, ax = plt.subplots(figsize=(7, 3.6)); bars = ax.bar([c[0] for c in cpus], [c[1] for c in cpus], color=C["blue"])
for b_, c in zip(bars, cpus):
    ax.text(b_.get_x() + b_.get_width() / 2, c[1] + .06, f"{c[1]:.2f} tok/s\n~{c[2]:.0f} GB/s", ha="center", fontsize=9)
ax.set_ylim(0, 3.9); ax.set_ylabel("decode tokens/s (mean over requests)"); ax.set_title("Same 4-vCPU runner label, 2.8x spread in speed (hardware lottery)")
plt.tight_layout(); plt.savefig(OUT + "fig_decode_by_cpu.png"); plt.close()

# ---------------------------------------------------------------- 9. entropy of ternary code
from math import erf, sqrt, exp, pi
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2))); ts = np.linspace(0.05, 1.6, 200); Hs, mses = [], []
for t in ts:
    p0 = Phi(t) - Phi(-t); p1 = (1 - p0) / 2; Hs.append(-sum(p * math.log2(p) for p in (p0, p1, p1)))
    tail = 2 * (1 - Phi(t)); m = (2 * exp(-t * t / 2) / sqrt(2 * pi)) / tail; mses.append(1 - tail * m * m)
fig, ax = plt.subplots(figsize=(7.4, 3.8)); ax.plot(ts, Hs, color=C["blue"], label="code entropy H (bits / weight)"); ax.axhline(math.log2(3), color=C["gray"], ls="--", label="fixed-length log2 3 = 1.585")
ax.set_xlabel("threshold t (in units of sigma)"); ax.set_ylabel("bits"); ax2 = ax.twinx(); ax2.plot(ts, mses, color=C["red"], label="MSE (N(0,1) weights)"); ax2.set_ylabel("MSE"); ax2.grid(False)
i = int(np.argmin(mses)); ax.axvline(ts[i], color=C["green"], ls=":"); ax.text(ts[i] + .03, 1.0, f"MSE-optimal t={ts[i]:.2f}\nH={Hs[i]:.3f} bits", color=C["green"], fontsize=9)
ax.legend(loc="lower right", frameon=False, fontsize=8.5); ax2.legend(loc="upper right", frameon=False, fontsize=8.5); ax.set_title("A Gaussian ternary code has entropy below log2(3)")
plt.tight_layout(); plt.savefig(OUT + "fig_ternary_entropy.png"); plt.close()

# ---------------------------------------------------------------- 10. long-context latency (cold vs cached)
lc = [r for r in rows if r["suite"] == "long_context"]; lab = ["1k", "2k", "4k", "8k"]; cold, warm = [], []
for L in lab:
    rs = [r for r in lc if f"-{L}-" in r["test"]]; c = [r["latency_s"] for r in rs if "q1" in r["test"]]; wv = [r["latency_s"] for r in rs if "q1" not in r["test"]]
    cold.append(c[0] if c else 0); warm.append(float(np.median(wv)) if wv else 0)
x = np.arange(4); fig, ax = plt.subplots(figsize=(7.2, 3.8)); ax.bar(x - .2, cold, .4, color=C["red"], label="1st question (cold prefill)"); ax.bar(x + .2, warm, .4, color=C["green"], label="later questions (prompt cache)")
for i in range(4):
    ax.text(i - .2, cold[i] + 8, f"{cold[i]:.0f}s", ha="center", fontsize=9); ax.text(i + .2, warm[i] + 8, f"{warm[i]:.0f}s", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(["1k", "2k", "4k", "8k*"]); ax.set_ylabel("latency per question (s)")
ax.set_title("Long-context cost is almost all prefill\n(*8k ran in a separate run on a faster CPU - not directly comparable)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT + "fig_long_context_latency.png"); plt.close()
print("figures written:", sorted(__import__("os").listdir(OUT)))
