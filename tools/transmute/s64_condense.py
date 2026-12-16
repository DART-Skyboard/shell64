#!/usr/bin/env python3
"""Shell 64 'condensed' profile: one data point (state) per distinct value per shell/tool group, plus an
entropy-coded occurrence stream that says where each state applies. Exact mode keeps every value; the lossy
'merge' mode folds near-identical points onto one aligned angle that already exists on the tensor's ladder.

A condensed tensor =  dictionary of distinct states (each state once, packed exactly as in s64_transmute)
                    + ANS-coded stream of dictionary ids (one id per occurrence, in stream order)
No raw float values are stored; the dictionary holds states (tool, field, kind, angle) only.
"""
import json, math, os, sys, time
import numpy as np
import constriction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T

FP4_LADDER = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float64)

# ---------------- dictionary + ANS occurrence stream (exact) ----------------
def build_dictionary(states):
    """states: uint64 packed states -> (dictionary of distinct states, ids per occurrence)."""
    d, ids = np.unique(states, return_inverse=True)
    return d, ids.astype(np.int32)

def ans_encode(ids, nsym):
    counts = np.bincount(ids, minlength=nsym).astype(np.float64)
    probs = np.maximum(counts, 0.5) / max(1.0, counts.sum())          # every dictionary entry gets non-zero mass
    model = constriction.stream.model.Categorical(probs / probs.sum(), perfect=False)
    enc = constriction.stream.stack.AnsCoder(); enc.encode_reverse(ids, model)
    return enc.get_compressed(), counts

def ans_decode(words, counts, n):
    probs = np.maximum(counts, 0.5) / max(1.0, counts.sum())
    model = constriction.stream.model.Categorical(probs / probs.sum(), perfect=False)
    return constriction.stream.stack.AnsCoder(words).decode(model, n)

def entropy_bits(counts):
    c = counts[counts > 0].astype(np.float64); p = c / c.sum()
    return float(-(c * np.log2(p)).sum())

def condensed_size_bits(dictionary, counts, coded_words, state_bits):
    # dictionary states + per-entry count (32 bit, rebuilds the ANS model) + coded stream
    return dictionary.size * (state_bits + 32) + coded_words.size * 32

def condense_exact(tool_code, rule, sign, mag, verify=True):
    st = T.encode_states(tool_code, rule, sign, mag)
    d, ids = build_dictionary(st)
    words, counts = ans_encode(ids, d.size)
    ok = None
    if verify:
        back = d[ans_decode(words, counts, ids.size)]
        s2, m2, bad = T.decode_states(back, rule, tool_code)
        ok = bool(bad == 0 and np.array_equal(s2, sign) and np.array_equal(m2, mag))
    return {"states": int(st.size), "distinct": int(d.size), "bits": condensed_size_bits(d, counts, words, rule["state_bits"]),
            "entropy_bits": entropy_bits(counts), "exact": ok}

# ---------------- lossy merge onto existing aligned angles ----------------
def fp4_merge_map(hist_mag, keep):
    """Map FP4 magnitude codes 0..7 onto a subset 'keep' (codes, includes 0) by nearest ladder value.
    Each merged point takes the existing angle of its kept code (one aligned angle for the whole group)."""
    keep = np.array(sorted(set(keep) | {0})); vals = FP4_LADDER[keep]
    return keep[np.abs(FP4_LADDER[:, None] - vals[None, :]).argmin(1)]

def best_fp4_subset(hist_mag, k_nonzero):
    """Pick the k nonzero ladder codes (plus 0) that minimise weighted squared error under nearest mapping."""
    from itertools import combinations
    best = None
    for keep in combinations(range(1, 8), k_nonzero):
        m = fp4_merge_map(hist_mag, keep)
        err = float((hist_mag * (FP4_LADDER - FP4_LADDER[m]) ** 2).sum())
        if best is None or err < best[0]: best = (err, keep, m)
    return best[1], best[2]

def bf16_to_float(u16): return (u16.astype(np.uint32) << 16).view(np.float32)

def mxfp4_dequant(nibbles, scale_e, block=32):
    """nibbles: uint8 codes per logical value (rows x cols), scale_e: uint8 per block -> float32."""
    v = FP4_LADDER[nibbles & 7] * np.where(nibbles >> 3, -1.0, 1.0)
    s = np.ldexp(1.0, scale_e.astype(np.int32) - 127)
    return (v.reshape(*scale_e.shape, block) * s[..., None]).reshape(nibbles.shape).astype(np.float32)

def to_mxfp4(w, block=32, rows=512):
    """Quantise float weights to MXFP4 (E2M1 + E8M0 block scale): the merge used for BF16/F32 tensors. Row-chunked."""
    r, c = w.shape; nib = np.empty((r, c), np.uint8); E = np.empty((r, c // block), np.uint8)
    mids = (FP4_LADDER[1:] + FP4_LADDER[:-1]) / 2
    for o in range(0, r, rows):
        b = w[o:o + rows].reshape(-1, c // block, block).astype(np.float64)
        amax = np.abs(b).max(-1); e = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-38))) - 2, -127)
        e = np.clip(e, -127, 127); sc = np.ldexp(1.0, e.astype(np.int32))
        code = np.searchsorted(mids, np.abs(b) / sc[..., None]).astype(np.uint8)
        nib[o:o + rows] = (code | (np.signbit(b).astype(np.uint8) << 3)).reshape(-1, c)
        E[o:o + rows] = (e + 127).astype(np.uint8)
    return nib, E

# ---------------- grouping: tool, then shell, then FRP stage ----------------
# FRP stage of a tensor inside its layer, by its place in the layer's dataflow. LEATR v2.1 (PDF) section 3-4: BRPN
# foundation = frp[], reflex = f[r], performance = fr[p]; "foundation precedes reflex, which precedes performance", each
# step carrying less function than the one before. Tensors that first read the stream (norms, wqkv, up, router) are
# Foundation; tensors that size or re-weight inside a branch (Knife block scales, expert output norms) are Reflex;
# tensors that write the result back toward the residual (wo, down, residual blends, output) are Performance.
FRP_ORDER = ["Foundation", "Reflex", "Performance"]
def frp_stage(name):
    if any(k in name for k in ("attention.wo", "down", "residual.scale", "output.weight")): return "Performance"
    if any(k in name for k in ("_scale", "expert_output_norm")): return "Reflex"
    return "Foundation"

def group_key(name):
    role, tool, shell = T.role_of(name)
    return (T.TOOLS.index(tool), ["GEO", "MAR", "AERO"].index(shell), FRP_ORDER.index(frp_stage(name)))

def group_label(key):
    return f"{T.TOOLS[key[0]]}/{['GEO', 'MAR', 'AERO'][key[1]]}/{FRP_ORDER[key[2]]}"

def rel_errors(w, w2):
    d = np.abs(w2.astype(np.float64) - w.astype(np.float64)); a = np.abs(w.astype(np.float64))
    return {"rel_frobenius": float(np.sqrt((d ** 2).sum() / max((a ** 2).sum(), 1e-300))),
            "mean_abs_rel": float(d.mean() / max(a.mean(), 1e-300)), "max_abs_rel": float(d.max() / max(a.max(), 1e-300))}

def cosine(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def silu(x): return x / (1.0 + np.exp(-x))


# ---------------- shared patterns: one data point per repeated meaning (lossy) ----------------
def snap_to_ladder(cb):
    """Every entry of a pattern must be an existing MXFP4 ladder state (aligned angle 0 / +-6.4 ... +-44.8 deg)."""
    v = FP4_LADDER; s = np.sign(cb); m = np.abs(cb)
    return (s * v[np.abs(m[..., None] - v).argmin(-1)]).astype(np.float32)

def assign_patterns(X, cb, ch=1 << 18):
    out = np.empty(len(X), np.int32); c2 = (cb ** 2).sum(1)
    for o in range(0, len(X), ch):
        out[o:o + ch] = (c2[None, :] - 2 * X[o:o + ch] @ cb.T).argmin(1)
    return out

def train_patterns(X, K, it=12, seed=0):
    """K patterns of g = X.shape[1] consecutive ladder states for one (tool, shell, FRP) group (k-means, then snapped)."""
    rng = np.random.default_rng(seed); cb = X[rng.choice(len(X), K, replace=False)].astype(np.float32).copy()
    for _ in range(it):
        a = assign_patterns(X, cb)
        for k in range(K):
            m = a == k
            cb[k] = X[m].mean(0) if m.any() else X[rng.integers(len(X))]
    return snap_to_ladder(cb)
