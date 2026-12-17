#!/usr/bin/env python3
"""Condensing experiment on real Ergo shards (local only). Prints and writes a JSON report."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T
import s64_condense as C

W = "/var/tmp/s64work"; OUT = "/workspace/shell64-research/condense_report.json"
rep = {"tensors": {}, "lossy": {}, "forward": {}}
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def tensor(path, name):
    start, h = T.read_st_header(path); v = h[name]; a, b = v["data_offsets"]
    return np.memmap(path, np.uint8, "r", offset=start + a, shape=(b - a,)), v

def ans_bits(ids, nsym):
    words, counts = C.ans_encode(ids.astype(np.int32), nsym)
    back = C.ans_decode(words, counts, ids.size)
    assert np.array_equal(back, ids), "ANS round trip failed"
    return words.size * 32 + nsym * 32

def codes_of(kind, raw):
    s, m = T.split_sign_mag(kind, np.asarray(raw))
    if kind == "mxfp4_e2m1": return ((s << 3) | m.astype(np.uint8)).astype(np.int32), 16
    if kind == "e8m0": return np.asarray(raw).astype(np.int32), 256
    if kind == "bf16": return np.asarray(raw).view(np.uint16).astype(np.int32), 65536
    u, ids = np.unique(np.asarray(raw).view(np.uint32), return_inverse=True); return ids.astype(np.int32), u.size

def exact_tensor(path, name, sample_states=256 * 1024 * 1024):
    raw, v = tensor(path, name); kind = T.src_kind(name, v["dtype"])
    n = T.logical_count(kind, raw.size); bpv = T.chunk_bytes(kind)
    # full histogram -> entropy (bound for the occurrence stream); ANS measured on a contiguous sample and on full if small
    if kind in ("mxfp4_e2m1", "e8m0", "bf16"):
        nsym = {"mxfp4_e2m1": 16, "e8m0": 256, "bf16": 65536}[kind]; hist = np.zeros(nsym, np.int64)
        step = 1 << 28
        for o in range(0, raw.size, step):
            c, _ = codes_of(kind, raw[o:o + step]); hist += np.bincount(c, minlength=nsym)
    else:
        c, nsym = codes_of(kind, raw); hist = np.bincount(c, minlength=nsym)
    H = C.entropy_bits(hist); distinct = int((hist > 0).sum())
    ns = min(n, sample_states); c, nsym2 = codes_of(kind, raw[: int(ns * bpv)])
    if kind == "f32": nsym2 = int(c.max()) + 1
    meas = ans_bits(c, nsym2); ratio_meas = meas / max(1.0, C.entropy_bits(np.bincount(c, minlength=nsym2)))
    state_bits = {"mxfp4_e2m1": 16, "e8m0": 16, "bf16": 20, "f32": 33}[kind]
    est_bits = H * ratio_meas + distinct * (state_bits + 32)
    r = {"kind": kind, "states": n, "distinct_states": distinct, "src_bytes": int(raw.size), "entropy_bits_per_value": H / n,
         "condensed_bytes": est_bits / 8, "ratio_vs_source": est_bits / 8 / raw.size, "ans_sample_states": int(ns), "ans_overhead": ratio_meas}
    rep["tensors"][name] = r
    log(f"exact {name:52s} {kind:10s} H={H/n:6.3f} b/v distinct={distinct:8d} ratio={r['ratio_vs_source']:.3f}")
    return r

def fp4_context_gain(path, name):
    raw, v = tensor(path, name); sc, _ = tensor(path, name + "_scale")
    rows = 64 * v["shape"][1] if False else None
    n_bytes = 1 << 26; nib = np.empty(n_bytes * 2, np.uint8); b = np.asarray(raw[:n_bytes]); nib[0::2] = b & 15; nib[1::2] = b >> 4
    e = np.repeat(np.asarray(sc[: nib.size // 32]), 32)
    joint = np.bincount(e.astype(np.int64) * 16 + nib, minlength=256 * 16).reshape(256, 16)
    Hc = sum(C.entropy_bits(row) for row in joint if row.sum()) / nib.size
    H0 = C.entropy_bits(np.bincount(nib, minlength=16)) / nib.size
    prev = np.bincount(nib[:-1].astype(np.int64) * 16 + nib[1:], minlength=256).reshape(16, 16)
    H1 = sum(C.entropy_bits(row) for row in prev if row.sum()) / (nib.size - 1)
    rep["lossy"][name + ".context"] = {"H0": H0, "H_given_block_scale": Hc, "H_given_previous": H1}
    log(f"context {name}: H0={H0:.3f} H|scale={Hc:.3f} H|prev={H1:.3f} bits")

def expert_mats(path, layer, e):
    out = {}
    for nm, shp in (("up_proj", (4096, 8192)), ("down_proj", (8192, 4096))):
        raw, v = tensor(path, f"layers.{layer}.feed_forward.{nm}"); sc, sv = tensor(path, f"layers.{layer}.feed_forward.{nm}_scale")
        per = raw.size // 256; b = np.asarray(raw[e * per:(e + 1) * per])
        nib = np.empty(b.size * 2, np.uint8); nib[0::2] = b & 15; nib[1::2] = b >> 4
        sper = sc.size // 256; s = np.asarray(sc[e * sper:(e + 1) * sper]).reshape(shp[0], shp[1] // 32)
        out[nm] = (nib.reshape(shp), s)
    return out

def fp4_lossy(path, layer, experts=(0, 1, 2, 3)):
    up_raw, _ = tensor(path, f"layers.{layer}.feed_forward.up_proj")
    b = np.asarray(up_raw[: 1 << 28]); hist16 = np.bincount(b & 15, minlength=16) + np.bincount(b >> 4, minlength=16)
    hist_mag = hist16[:8] + hist16[8:]
    rng = np.random.default_rng(1); x = rng.standard_normal((64, 8192)).astype(np.float32)
    mats = [expert_mats(path, layer, e) for e in experts]
    def fwd(m):
        up = C.mxfp4_dequant(*m["up_proj"]); dn = C.mxfp4_dequant(*m["down_proj"])
        return (C.silu(x @ up.T) @ dn.T), up, dn
    ref = [fwd(m) for m in mats]
    for k in (3, 2, 1):
        keep, mp = C.best_fp4_subset(hist_mag.astype(np.float64), k)
        lut = np.array([mp[c & 7] | (c & 8 if mp[c & 7] else 0) for c in range(16)], np.uint8)
        merged_hist = np.bincount(lut, weights=hist16, minlength=16)
        bits = C.entropy_bits(merged_hist) / hist16.sum()
        cos, errs = [], []
        for m, (y0, up0, dn0) in zip(mats, ref):
            mm = {nm: (lut[nib], s) for nm, (nib, s) in m.items()}
            y1, up1, dn1 = fwd(mm); cos.append(C.cosine(y0, y1)); errs.append(C.rel_errors(up0, up1))
        levels = sorted({0.0} | {float(C.FP4_LADDER[c]) for c in keep})
        rep["lossy"][f"fp4_keep{2*k+1}"] = {"levels": levels, "bits_per_value": bits, "expert_cosine": cos,
            "rel_frobenius": float(np.mean([e["rel_frobenius"] for e in errs])), "mean_abs_rel": float(np.mean([e["mean_abs_rel"] for e in errs])),
            "max_abs_rel": float(np.max([e["max_abs_rel"] for e in errs]))}
        log(f"fp4 {2*k+1}-level {levels}: {bits:.3f} b/v, cos {np.mean(cos):.4f} (min {np.min(cos):.4f}), relF {rep['lossy'][f'fp4_keep{2*k+1}']['rel_frobenius']:.3f}")

def bf16_lossy(path):
    rng = np.random.default_rng(2); x = rng.standard_normal((32, 8192)).astype(np.float32)
    def load(nm):
        raw, v = tensor(path, nm); return C.bf16_to_float(np.asarray(raw).view(np.uint16)).reshape(v["shape"])
    up = load("layers.0.feed_forward.up.weight"); dn = load("layers.0.feed_forward.down.weight")
    y0 = C.silu(x @ up.T) @ dn.T
    for variant in ("mxfp4", "mxfp4_keep5", "mxfp4_keep3"):
        mats = []; bits_tot = 0.0; nvals = 0; errs = []
        for w in (up, dn):
            nib, e = C.to_mxfp4(w)
            if variant != "mxfp4":
                k = 2 if variant.endswith("5") else 1
                hm = np.bincount(nib.ravel() & 7, minlength=8).astype(np.float64); keep, mp = C.best_fp4_subset(hm, k)
                lut = np.array([mp[c & 7] | (c & 8 if mp[c & 7] else 0) for c in range(16)], np.uint8); nib = lut[nib]
            h16 = np.bincount(nib.ravel(), minlength=16); he = np.bincount(e.ravel(), minlength=256)
            bits_tot += C.entropy_bits(h16) + C.entropy_bits(he); nvals += nib.size
            w2 = C.mxfp4_dequant(nib, e); errs.append(C.rel_errors(w, w2)); mats.append(w2)
        y1 = C.silu(x @ mats[0].T) @ mats[1].T
        rep["lossy"]["bf16_" + variant] = {"bits_per_value": bits_tot / nvals, "ratio_vs_bf16": bits_tot / nvals / 16,
            "dense_ffn_cosine": C.cosine(y0, y1), "rel_frobenius": float(np.mean([e["rel_frobenius"] for e in errs])),
            "mean_abs_rel": float(np.mean([e["mean_abs_rel"] for e in errs])), "max_abs_rel": float(np.max([e["max_abs_rel"] for e in errs]))}
        log(f"bf16 {variant}: {bits_tot/nvals:.3f} b/v ({bits_tot/nvals/16:.3f} of bf16), dense FFN cos {C.cosine(y0, y1):.4f}")

def f32_lossy(path, name, n=1 << 24):
    raw, v = tensor(path, name); x = np.asarray(raw[: n * 4]).view(np.float32)
    u = x.view(np.uint32); r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)     # bf16 round-to-nearest-even
    x2 = C.bf16_to_float(r); H = C.entropy_bits(np.bincount(r, minlength=65536)) / r.size
    rep["lossy"]["f32_to_bf16:" + name] = {"bits_per_value": H, "ratio_vs_f32": H / 32, **C.rel_errors(x, x2)}
    log(f"f32->bf16 {name}: {H:.3f} b/v ({H/32:.3f}), relF {rep['lossy']['f32_to_bf16:' + name]['rel_frobenius']:.2e}")

if __name__ == "__main__":
    s2 = f"{W}/model-00002-of-00065.safetensors"; s3 = f"{W}/model-00003-of-00065.safetensors"; s1 = f"{W}/model-00001-of-00065.safetensors"
    for p in (s2, s3):
        if not os.path.exists(p): continue
        start, h = T.read_st_header(p)
        for nm in sorted(h, key=T.stream_order): exact_tensor(p, nm)
        json.dump(rep, open(OUT, "w"), indent=1)
    if os.path.exists(s3):
        fp4_context_gain(s3, "layers.1.feed_forward.up_proj")
        fp4_lossy(s3, 1); json.dump(rep, open(OUT, "w"), indent=1)
    bf16_lossy(s2); json.dump(rep, open(OUT, "w"), indent=1)
    if os.path.exists(s1): f32_lossy(s1, "tok_embeddings.weight")
    f32_lossy(s2, "layers.0.attention_norm.weight", n=8192)
    json.dump(rep, open(OUT, "w"), indent=1); log("done")
