"""Illustrative packers matching the PUBLISHED SIZES of PQ2_0 (34 B/128) and PTQ1_0 (28 B/128).
The exact bit order inside PrismML's kernels may differ - sizes and information content are what is verified here."""
import struct
import numpy as np


def pack_pq2_0(t, scale):
    """128 trits in {-1,0,1} -> 2-byte fp16 scale + 32 bytes (4 two-bit codes per byte, code = t+1)."""
    assert len(t) == 128
    q = (np.asarray(t, dtype=np.int64) + 1).astype(np.uint8).reshape(32, 4)
    body = (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)
    return np.float16(scale).tobytes() + body.tobytes()


def unpack_pq2_0(blob):
    s = np.frombuffer(blob[:2], dtype=np.float16)[0]
    b = np.frombuffer(blob[2:], dtype=np.uint8)
    q = np.stack([(b >> k) & 3 for k in (0, 2, 4, 6)], axis=1).reshape(-1)
    return q.astype(np.int64) - 1, float(s)


def pack_ptq1_0(t, scale):
    """128 trits -> 24 B (120 trits, 5 per byte in base 3) + 2 B (last 8 trits, 4 per byte) + 2 B fp16 scale = 28 B."""
    d = (np.asarray(t, dtype=np.int64) + 1)
    main = d[:120].reshape(24, 5)
    qs = (main * (3 ** np.arange(5))).sum(axis=1).astype(np.uint8)
    qh = (d[120:].reshape(2, 4) * (3 ** np.arange(4))).sum(axis=1).astype(np.uint8)
    return qs.tobytes() + qh.tobytes() + np.float16(scale).tobytes()


def unpack_ptq1_0(blob):
    qs = np.frombuffer(blob[:24], dtype=np.uint8).astype(np.int64)
    qh = np.frombuffer(blob[24:26], dtype=np.uint8).astype(np.int64)
    s = np.frombuffer(blob[26:28], dtype=np.float16)[0]
    out = []
    for v, n in [(x, 5) for x in qs] + [(x, 4) for x in qh]:
        for _ in range(n):
            out.append(v % 3); v //= 3
    return np.array(out) - 1, float(s)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for trial in range(1000):
        t = rng.choice([-1, 0, 1], 128, p=[.27, .46, .27]); s = float(rng.uniform(.01, .5))
        a = pack_pq2_0(t, s); b = pack_ptq1_0(t, s)
        assert len(a) == 34 and len(b) == 28
        ta, sa = unpack_pq2_0(a); tb, sb = unpack_ptq1_0(b)
        assert (ta == t).all() and (tb == t).all() and np.float16(s) == np.float16(sa) == np.float16(sb)
    print("1000 random blocks round-trip exactly: PQ2_0 = 34 B (2.125 bpw), PTQ1_0 = 28 B (1.75 bpw)")
    print("max code value in a PTQ1_0 byte:", 3 ** 5 - 1, "<= 255  (3^5 = 243)")
