#!/usr/bin/env python3
"""Exactness tests for s64_transmute on synthetic safetensors covering every source dtype and edge value."""
import json, os, re, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T

# ash-radian grammar exactly: up to 6 decimals
STATE_RE = re.compile(r"^([mpehskr])(f?)(d-|d\+|db-?|d)(\d{1,3}\.\d{1,6})$")

def write_st(path, tensors):
    hdr, blobs, off = {}, [], 0
    for name, (dtype, shape, raw) in tensors.items():
        raw = bytes(raw); hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}; blobs.append(raw); off += len(raw)
    hj = json.dumps(hdr).encode(); hj += b" " * ((-len(hj)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj))); f.write(hj)
        for b in blobs: f.write(b)

def main():
    rng = np.random.default_rng(64)
    T.CHUNK = 1 << 12                                 # force many chunks per tensor
    bf = (rng.standard_normal(50_001).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    bf = np.concatenate([bf, np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x0001, 0x8001, 0x7F7F], np.uint16)])
    # F32 inside the grammar: magnitudes in [0.25, 8) span 5 binary exponents = 41.9M codes <= 45M (6 decimals)
    f32v = np.clip(np.abs(rng.standard_normal(30_003).astype(np.float32)) * 2, 0.25, 7.99) * np.where(rng.random(30_003) < 0.5, -1, 1).astype(np.float32)
    f32 = np.concatenate([f32v.astype(np.float32), np.array([0.0, -0.0, 0.25, -7.99], np.float32)]).view(np.uint8)
    wv = (2.0 ** rng.uniform(-10, 10, 40_000)).astype(np.float32) * np.where(rng.random(40_000) < 0.5, -1, 1).astype(np.float32)
    f32w = np.concatenate([wv, np.array([0.0, -0.0, 2.0 ** -10, -(2.0 ** 10 - 2.0 ** -13)], np.float32)]).astype(np.float32).view(np.uint8)
    xv = (2.0 ** rng.uniform(-17, 20, 60_000)).astype(np.float32) * np.where(rng.random(60_000) < 0.5, -1, 1).astype(np.float32)
    f32x = np.concatenate([xv, np.array([0.0, -0.0, 2.0 ** -17, -(2.0 ** 20)], np.float32)]).astype(np.float32).view(np.uint8)
    fp4 = rng.integers(0, 256, 4096 * 3 + 2, dtype=np.uint8); fp4[:16] = np.arange(16, dtype=np.uint8) * 17
    e8 = rng.integers(0, 256, 4097, dtype=np.uint8)
    tensors = {
        "layers.1.attention.wo.weight": ("BF16", [bf.size], bf.view(np.uint8)),
        "layers.1.attention_norm.weight": ("F32", [f32.size // 4], f32),
        "layers.1.feed_forward.up_proj": ("U8", [fp4.size], fp4),
        "layers.1.feed_forward.up_proj_scale": ("U8", [e8.size], e8),
        "tok_embeddings.weight": ("F32", [4, 3], np.arange(12, dtype=np.float32).view(np.uint8)),
        # wide F32 (2^-10 .. 2^10, 20 exponents ~ 168M codes): needs kind/field refinement bands, must stay exact
        "layers.1.ffn_norm.weight": ("F32", [f32w.size // 4], f32w),
        # very wide F32 (2^-17 .. 2^20, 37 exponents ~ 310M codes, like Ergo's tok_embeddings): 7 bands -> borrows the next tool
        "tok_embeddings2.weight": ("F32", [f32x.size // 4], f32x),
    }
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "t.safetensors"), os.path.join(d, "t.s64")
        write_st(src, tensors)
        hdr, st = T.convert(src, dst, workers=2)
        assert st["all_exact"] and st["illegal_states"] == 0, st
        h2 = T.read_header(dst); assert h2["tensors"].keys() == hdr["tensors"].keys()
        # no raw source bytes in the output body: the header has no value tables, and the body is states only
        start, sh = T.read_st_header(src)
        raw_all = open(src, "rb").read(); body = open(dst, "rb").read()
        seen = 0
        for name, e in h2["tensors"].items():
            r = e["rule"]; a, b = sh[name]["data_offsets"]; src_raw = np.frombuffer(raw_all[start + a:start + b], np.uint8)
            buf = body[h2["body_offset"] + e["offset"]: h2["body_offset"] + e["offset"] + e["nbytes"]]
            states = T.unpack(buf, e["states"], r["state_bits"])
            s, m, bad = T.decode_states(states, r, T.TOOLS.index(e["tool"]))
            assert bad == 0 and np.array_equal(T.join_sign_mag(e["source_dtype"], s, m), src_raw), name
            texts = T.states_to_text(states, r)
            for t in texts:
                mm = STATE_RE.match(t); assert mm, t
                assert float(mm.group(4)) <= 45.0, t
            sg, mg = T.split_sign_mag(e["source_dtype"], src_raw)
            src_codes = (sg.astype(np.uint64) << np.uint64(40)) | mg
            # one-to-one: distinct source codes <-> distinct states
            assert len(set(zip(src_codes.tolist(), states.tolist()))) == len(set(src_codes.tolist())) == len(set(states.tolist())), name
            seen += e["states"]
            print(f"{name:40s} {e['source_dtype']:10s} tool={e['tool']} shell={e['shell']} prec={r['prec']} bits={r['state_bits']} bands={r['bands']} field={e['field_state']} e.g. {texts[:3]}")
        e = h2["tensors"]["layers.1.ffn_norm.weight"]
        assert e["rule"]["bands"] == 4, e["rule"]
        buf = body[h2["body_offset"] + e["offset"]: h2["body_offset"] + e["offset"] + e["nbytes"]]
        tx = T.states_to_text(T.unpack(buf, e["states"], e["rule"]["state_bits"]), e["rule"])
        prefixes = sorted(set(re.match(r"^(mf?d[+-]?b?-?)", t).group(1) for t in tx))
        print("banded F32 kinds used:", prefixes)
        for need in ("md+", "md-", "mdb", "mdb-", "mfd+", "mfd-", "mfdb", "mfdb-"):
            assert need in prefixes, (need, prefixes)
        e = h2["tensors"]["tok_embeddings2.weight"]
        assert e["rule"]["bands"] == 7 and e["rule"]["tools"] == ["e", "h"], e["rule"]
        buf = body[h2["body_offset"] + e["offset"]: h2["body_offset"] + e["offset"] + e["nbytes"]]
        tx = T.states_to_text(T.unpack(buf, e["states"], e["rule"]["state_bits"]), e["rule"])
        print("7-band F32 tools used:", sorted(set(t[0] for t in tx)), "share in borrowed tool:", round(sum(t[0] == "h" for t in tx) / len(tx), 4))
        e = h2["tensors"]["layers.1.feed_forward.up_proj"]
        lut = T.encode_states(3, e["rule"], (np.arange(16, dtype=np.uint8) >> 3), (np.arange(16) & 7).astype(np.uint64))
        print("fp4 nibbles 0..15 ->", T.states_to_text(lut, e["rule"]))
        # a wide-range F32 tensor must be refused (no grammar extension), and nothing written
        wide = os.path.join(d, "w.safetensors"); write_st(wide, {"norm.weight": ("F32", [3], np.array([1e-30, 1.0, 1e30], np.float32).view(np.uint8))})
        try:
            T.convert(wide, os.path.join(d, "w.s64"), workers=1); raise AssertionError("wide F32 should be refused")
        except T.PrecisionLimit as e:
            assert not os.path.exists(os.path.join(d, "w.s64")); print("refused as required:", str(e).splitlines()[1].strip()[:140])
        print("OK", seen, "states exact", st)

if __name__ == "__main__":
    main()
