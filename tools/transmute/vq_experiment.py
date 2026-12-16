#!/usr/bin/env python3
"""Shared-pattern ('one data point per repeated meaning') variants for the 100 GB free-tier budget. Local only.
Groups of g consecutive FP4 states inside a 32-value block are replaced by one dictionary entry (a pattern of g states
that already exist on the MXFP4 ladder), shared by the whole (tool, shell, FRP) group; the block's Knife scale is kept.
Measures bits/weight (entropy-coded ids + dictionary) and fidelity on layer-1 experts 0-3 (up+down, SiLU FFN)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_condense as C
from condense_experiment import expert_mats, tensor
S3 = "/var/tmp/s64work/model-00003-of-00065.safetensors"; OUT = "/workspace/shell64-research/vq_report" + ("_" + "_".join(sys.argv[1:]) if sys.argv[1:] else "") + ".json"
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
LAD = np.concatenate([C.FP4_LADDER, -C.FP4_LADDER])           # nibble code -> FP4 value (8 = -0)
kmeans = C.train_patterns; assign = C.assign_patterns; snap = lambda cb: cb
rng = np.random.default_rng(1); x = rng.standard_normal((64, 8192)).astype(np.float32)
experts = (0, 1, 2, 3); mats = [expert_mats(S3, 1, e) for e in experts]
def fwd(up, dn): return C.silu(x @ up.T) @ dn.T
ref = []
for m in mats:
    up = C.mxfp4_dequant(*m["up_proj"]); dn = C.mxfp4_dequant(*m["down_proj"]); ref.append((fwd(up, dn), up, dn))
rep = {}
for g, K in tuple(tuple(map(int, s.split("x"))) for s in (sys.argv[1:] or ["8x256", "8x16", "16x256", "4x16"])):
    res = {}
    for nm in ("up_proj", "down_proj"):           # up = Foundation group, down = Performance group (h/GEO)
        X = np.concatenate([LAD[m[nm][0]].reshape(-1, g) for m in mats]).astype(np.float32)
        samp = X[np.random.default_rng(2).choice(len(X), min(len(X), 600000), replace=False)]
        cb = snap(kmeans(samp, K)); ids = assign(X, cb)
        H = C.entropy_bits(np.bincount(ids, minlength=K)); dict_bits = K * g * 16
        res[nm] = (cb, ids, H, dict_bits, X.size)
    bits = sum(r[2] for r in res.values()) / sum(r[4] for r in res.values())
    cos, errs = [], []
    off = {nm: 0 for nm in res}
    for i, (m, (y0, up0, dn0)) in enumerate(zip(mats, ref)):
        W = {}
        for nm in res:
            cb, ids, *_ = res[nm]; nib, s = m[nm]; n = nib.size // g
            vals = cb[ids[off[nm]:off[nm] + n]].reshape(nib.shape); off[nm] += n
            W[nm] = (vals.reshape(*s.shape, 32) * np.ldexp(1.0, s.astype(np.int32) - 127)[..., None]).reshape(nib.shape).astype(np.float32)
        y1 = fwd(W["up_proj"], W["down_proj"]); cos.append(C.cosine(y0, y1)); errs.append(C.rel_errors(up0, W["up_proj"])); errs.append(C.rel_errors(dn0, W["down_proj"]))
    r = {"group": g, "patterns": K, "bits_per_weight_ids": bits, "expert_cosine": cos,
         "rel_frobenius": float(np.mean([e["rel_frobenius"] for e in errs])), "mean_abs_rel": float(np.mean([e["mean_abs_rel"] for e in errs])),
         "max_abs_rel": float(np.max([e["max_abs_rel"] for e in errs]))}
    rep[f"pattern_g{g}_K{K}"] = r; json.dump(rep, open(OUT, "w"), indent=1)
    log(f"g={g} K={K}: {bits:.3f} b/w ids, cos {np.mean(cos):.4f} (min {np.min(cos):.4f}) relF {r['rel_frobenius']:.3f}")
# expert sharing: experts 0..3 replaced by their mean pair (0,1)->shared, (2,3)->shared (one data point per repeated meaning across experts)
cos = []
for a, b in ((0, 1), (2, 3)):
    upm = (ref[a][1] + ref[b][1]) / 2; dnm = (ref[a][2] + ref[b][2]) / 2
    for i in (a, b): cos.append(C.cosine(ref[i][0], fwd(upm, dnm)))
rep["expert_pair_merge"] = {"expert_cosine": cos}; json.dump(rep, open(OUT, "w"), indent=1)
log(f"expert pair merge: cos {np.mean(cos):.4f}"); log("done")
