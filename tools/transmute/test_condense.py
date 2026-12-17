#!/usr/bin/env python3
"""Tests for the condensed profile (synthetic, CPU, seconds)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T, s64_condense as C
rng = np.random.default_rng(7)
# exact: dictionary + ANS occurrence stream reproduces every state, for BF16 and FP4 sources
bf = (rng.standard_normal(200000).astype(np.float32) * 0.02).view(np.uint32) >> 16
bf = bf.astype(np.uint16); bf[:4] = [0, 0x8000, 0x7F7F, 0x0001]
s, m = T.split_sign_mag("bf16", bf); rule = T.make_rule("bf16", int(m[m > 0].min()), int(m.max()), "p")
r = C.condense_exact(T.TOOLS.index("p"), rule, s, m); assert r["exact"] and r["distinct"] < r["states"], r
nib = rng.integers(0, 16, 100000).astype(np.uint8); s4, m4 = T.split_sign_mag("mxfp4_e2m1", nib[0::2] | (nib[1::2] << 4))
r4 = C.condense_exact(T.TOOLS.index("h"), T.make_rule("mxfp4_e2m1", 1, 7, "h"), s4, m4); assert r4["exact"] and r4["distinct"] <= 16, r4
# lossy merge only lands on states that already exist on the ladder, and 0 stays 0
keep, mp = C.best_fp4_subset(np.ones(8), 1); assert mp[0] == 0 and set(mp.tolist()) <= set([0] + list(keep))
pats = C.train_patterns(np.concatenate([C.FP4_LADDER, -C.FP4_LADDER])[rng.integers(0, 16, (5000, 8))].astype(np.float32), 16)
assert np.isin(np.abs(pats), C.FP4_LADDER).all()
# grouping: tool, then shell, then FRP order
names = ["layers.30.feed_forward.down_proj", "layers.1.attention_norm.weight", "layers.1.feed_forward.up_proj_scale",
         "layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj", "layers.50.attention.wqkv.weight"]
lab = [C.group_label(k) for k in sorted(C.group_key(n) for n in names)]
assert lab == ["m/GEO/Foundation", "p/AERO/Foundation", "h/GEO/Foundation", "h/GEO/Performance", "h/MAR/Performance", "k/GEO/Reflex"], lab
# no pi anywhere in the transmute tools or spec
here = os.path.dirname(os.path.abspath(__file__))
for f in os.listdir(here):
    if f.endswith((".py", ".md")) and f != "test_condense.py":
        t = open(os.path.join(here, f), encoding="utf-8").read()
        assert "π" not in t and "math.pi" not in t and "np.pi" not in t, f
print("OK condense", r["states"], "bf16 states ->", r["distinct"], "dictionary states; fp4", r4["distinct"], "; groups", lab)
