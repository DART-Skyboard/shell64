#!/usr/bin/env python3
"""Tests for the exact condensed profile (.s64c): bit-exact round trip, same states as the .s64 index, grammar, corruption detection."""
import os, re, sys, tempfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T, s64_condensed as K
from test_transmute import write_st, STATE_RE

def main():
    rng = np.random.default_rng(65)
    T.CHUNK = 1 << 12; K.ANS_CHUNK = 1 << 12; K.HIST_BYTES = 1 << 13        # many chunks per tensor
    bf = (rng.standard_normal(50_001).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    bf = np.concatenate([bf, np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8001, 0x7F7F], np.uint16)])
    fp4 = rng.choice(16, 2 * (4096 * 3 + 2), p=np.r_[np.full(8, 0.1), np.full(8, 0.025)]).astype(np.uint8)
    fp4 = (fp4[0::2] | (fp4[1::2] << 4)).astype(np.uint8); fp4[:16] = np.arange(16, dtype=np.uint8) * 17
    e8 = rng.integers(118, 130, 4097, dtype=np.uint8); e8[0] = 255; e8[1] = 0
    wv = (2.0 ** rng.uniform(-10, 10, 40_000)).astype(np.float32) * np.where(rng.random(40_000) < 0.5, -1, 1).astype(np.float32)
    f32w = np.concatenate([wv, np.array([0.0, -0.0], np.float32)]).astype(np.float32).view(np.uint8)
    xv = (2.0 ** rng.uniform(-17, 20, 60_000)).astype(np.float32) * np.where(rng.random(60_000) < 0.5, -1, 1).astype(np.float32)
    f32x = xv.astype(np.float32).view(np.uint8)
    tensors = {
        "layers.1.attention.wo.weight": ("BF16", [bf.size], bf.view(np.uint8)),
        "layers.1.feed_forward.up_proj": ("U8", [fp4.size], fp4),
        "layers.1.feed_forward.up_proj_scale": ("U8", [e8.size], e8),
        "layers.30.feed_forward.down_proj": ("U8", [4096], np.zeros(4096, np.uint8)),          # one distinct state
        "layers.1.ffn_norm.weight": ("F32", [f32w.size // 4], f32w),                          # banded F32, direct coding
        "tok_embeddings.weight": ("F32", [f32x.size // 4], f32x),                              # 7 bands, borrows e -> h
    }
    with tempfile.TemporaryDirectory() as d:
        src, dst, idx = (os.path.join(d, x) for x in ("t.safetensors", "t.s64c", "t.s64"))
        write_st(src, tensors)
        hdr, st = K.convert(src, dst, workers=2, log=lambda *a: None)
        assert st["all_exact"], st
        assert st["codings"]["layers.1.attention.wo.weight"] == "ans" and st["codings"]["layers.1.feed_forward.up_proj"] == "ans"
        assert st["codings"]["tok_embeddings.weight"] == "direct" and st["tool_borrowing_tensors"]["tok_embeddings.weight"] == ["e", "h"]
        h = K.read_header(dst)
        assert [g["group"] for g in h["groups"]] == ["m/GEO/Foundation", "p/GEO/Performance", "e/GEO/Foundation", "h/GEO/Foundation",
                                                    "h/MAR/Performance", "k/GEO/Reflex"], h["groups"]
        # the condensed file carries exactly the same states as the plain .s64 index
        T.convert(src, idx, workers=2, log=lambda *a: None); hi = T.read_header(idx); body = open(idx, "rb").read()
        for name, e in h["tensors"].items():
            assert e["verified_exact"], name
            ei = hi["tensors"][name]; assert ei["rule"] == e["rule"], name
            buf = body[hi["body_offset"] + ei["offset"]: hi["body_offset"] + ei["offset"] + ei["nbytes"]]
            want = T.unpack(buf, ei["states"], ei["rule"]["state_bits"])
            got = np.concatenate(list(K.iter_states(dst, name, h)))
            assert np.array_equal(got, want), name
            if e["coding"] == "ans":
                ds, cnt = K.dictionary(dst, e)
                assert np.all(np.diff(ds.astype(np.int64)) > 0) and int(cnt.sum()) == e["states"], name       # each state once
                for t in T.states_to_text(ds, e["rule"]):
                    m = STATE_RE.match(t); assert m and float(m.group(4)) <= 45.0, t
        assert h["tensors"]["layers.30.feed_forward.down_proj"]["dict"]["entries"] == 1
        # corruption in a stream must be caught
        e = h["tensors"]["layers.1.attention.wo.weight"]; c = e["chunks"][1]
        with open(dst, "r+b") as f: f.seek(c["offset"] + 4); b = f.read(1); f.seek(c["offset"] + 4); f.write(bytes([b[0] ^ 0x5A]))
        with ProcessPoolExecutor(2) as ex: res = K.verify(dst, src, ex)
        assert res["layers.1.attention.wo.weight"] is False and sum(not v for v in res.values()) == 1, res
        sizes = {n: (e["coding"], e["nbytes"]) for n, e in h["tensors"].items()}
        print("OK condensed exact", st["states"], "states;", st["src_bytes"], "->", st["dst_bytes"], "bytes;", sizes)

if __name__ == "__main__":
    main()
