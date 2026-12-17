#!/usr/bin/env python3
"""Exact condensed size with dictionaries pooled per (tool, shell, FRP) group, in stream order. Local only."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T, s64_condense as C
from condense_experiment import tensor
W = "/var/tmp/s64work"; OUT = "/workspace/shell64-research/group_report.json"
SB = {"mxfp4_e2m1": 16, "e8m0": 16, "bf16": 20, "f32": 33}
groups = {}; per_tensor_bits = 0.0; src = 0
for p in (f"{W}/model-00002-of-00065.safetensors", f"{W}/model-00003-of-00065.safetensors"):
    start, h = T.read_st_header(p)
    for nm in sorted(h, key=T.stream_order):
        raw, v = tensor(p, nm); kind = T.src_kind(nm, v["dtype"]); src += raw.size
        if kind == "mxfp4_e2m1":
            hb = np.zeros(256, np.int64)
            for o in range(0, raw.size, 1 << 28): hb += np.bincount(np.asarray(raw[o:o + (1 << 28)]), minlength=256)
            hist = {i: int(hb[(np.arange(256) & 15) == i].sum() + hb[(np.arange(256) >> 4) == i].sum()) for i in range(16)}
        elif kind in ("e8m0", "bf16"):
            a = np.asarray(raw) if kind == "e8m0" else np.asarray(raw).view(np.uint16)
            c = np.bincount(a, minlength=256 if kind == "e8m0" else 65536); hist = {int(i): int(c[i]) for i in np.nonzero(c)[0]}
        else:
            u, c = np.unique(np.asarray(raw).view(np.uint32), return_counts=True); hist = dict(zip(u.tolist(), c.tolist()))
        cnt = np.array(list(hist.values()), np.float64)
        per_tensor_bits += C.entropy_bits(cnt) + len(hist) * (SB[kind] + 32)
        key = C.group_key(nm) + (kind,)
        g = groups.setdefault(key, {"hist": {}, "src": 0, "tensors": 0})
        for k2, c2 in hist.items(): g["hist"][k2] = g["hist"].get(k2, 0) + c2
        g["src"] += raw.size; g["tensors"] += 1
        print(time.strftime("%H:%M:%S"), nm, C.group_label(key[:3]), flush=True)
out = {"groups": {}, "src_bytes": src, "per_tensor_dictionary_bytes": per_tensor_bits / 8}
tot = 0.0
for key in sorted(groups):
    g = groups[key]; cnt = np.array(list(g["hist"].values()), np.float64)
    bits = C.entropy_bits(cnt) + len(cnt) * (SB[key[3]] + 32); tot += bits
    out["groups"][C.group_label(key[:3]) + ":" + key[3]] = {"tensors": g["tensors"], "src_bytes": g["src"], "distinct_states": len(cnt),
        "bits_per_value": C.entropy_bits(cnt) / cnt.sum(), "condensed_bytes": bits / 8, "ratio": bits / 8 / g["src"]}
out["pooled_bytes"] = tot / 8; out["pooled_ratio"] = tot / 8 / src; out["per_tensor_ratio"] = per_tensor_bits / 8 / src
json.dump(out, open(OUT, "w"), indent=1); print("pooled ratio", out["pooled_ratio"], "per-tensor ratio", out["per_tensor_ratio"])
