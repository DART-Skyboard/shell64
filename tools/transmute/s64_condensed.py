#!/usr/bin/env python3
"""Shell 64 exact condensed profile (.s64c): converter + reference decoder.

Every logical weight is still one Tool Radian state <tool>[f]<kind><angle> (s64_transmute rules, F32 kind/field bands included).
Instead of writing one packed state per weight, a tensor is written as
    dictionary  = each distinct state once (packed exactly as in the .s64 index), ascending by state value
    counts      = occurrences per dictionary entry (uint64; rebuilds the ANS model)
    streams     = dictionary ids in tensor order, rANS-coded (constriction AnsCoder), one independent stream per ANS_CHUNK states
Tensors are laid out by group: tool (m p e h s k r), then shell (GEO MAR AERO), then FRP stage (Foundation Reflex Performance),
then stream order. Tensors whose dictionary would not pay for itself (F32 norms/blends/embeddings: almost every value distinct)
use coding "direct": the plain packed .s64 state stream. Nothing is rounded; the converter verifies every tensor bit-exact by
decoding the written file with the reference decoder and comparing against the source bytes.
"""
import json, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import constriction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T
import s64_condense as C

MAGIC = b"S64RVC\x00\x01"
VERSION = 1
ALIGN = 64
RESERVE = 4 << 20                 # header region; body starts here
ANS_CHUNK = 1 << 24               # states per independent ANS stream (multiple of 8)
HIST_BYTES = 1 << 28
MAX_DICT = 1 << 16
NSYM = {"mxfp4_e2m1": 16, "e8m0": 256, "bf16": 65536}

# ---------------- symbols: each value's own bit pattern ----------------
def symbols(kind, raw):
    if kind == "mxfp4_e2m1":
        n = np.empty(raw.size * 2, np.uint8); n[0::2] = raw & 15; n[1::2] = raw >> 4; return n
    if kind == "e8m0": return raw
    if kind == "bf16": return raw.view(np.uint16)
    raise ValueError(kind)

def sym_sign_mag(kind, sym):
    sym = np.asarray(sym).astype(np.int64)
    if kind == "mxfp4_e2m1": return (sym >> 3).astype(np.uint8), (sym & 7).astype(np.uint64)
    if kind == "e8m0":       return np.zeros(sym.size, np.uint8), (sym + 1).astype(np.uint64)
    if kind == "bf16":       return (sym >> 15).astype(np.uint8), (sym & 0x7FFF).astype(np.uint64)
    raise ValueError(kind)

def sign_mag_sym(kind, sign, mag):
    sign = sign.astype(np.int64); mag = mag.astype(np.int64)
    if kind == "mxfp4_e2m1": return (sign << 3) | mag
    if kind == "e8m0":       return mag - 1
    if kind == "bf16":       return (sign << 15) | mag
    raise ValueError(kind)

def ans_model(counts):
    p = np.asarray(counts, np.float64); p = p / p.sum()
    return constriction.stream.model.Categorical(p, perfect=False)

def _align(f):
    pos = f.tell(); pad = (-pos) % ALIGN
    if pad: f.write(b"\0" * pad)
    return pos + pad

def _pack_all(states, bits):
    n = states.size; padn = (-n) % 8
    st = np.concatenate([states, np.zeros(padn, np.uint64)]) if padn else states
    return T.pack(st, bits)[: T.packed_len(n, bits)].tobytes()

def _imap(ex, fn, tasks, window=32):
    """Ordered map with at most 'window' tasks in flight (bounds buffered results)."""
    from collections import deque
    q = deque(); it = iter(tasks)
    for t in it:
        q.append(ex.submit(fn, t))
        if len(q) >= window: yield q.popleft().result()
    while q: yield q.popleft().result()

# ---------------- workers ----------------
def _hist(args):
    path, off, nbytes, kind = args
    mm = np.memmap(path, np.uint8, "r", offset=off, shape=(nbytes,)); sub = 1 << 24      # bounded memory per worker
    if kind == "mxfp4_e2m1":
        b = np.zeros(256, np.int64)
        for o in range(0, nbytes, sub): b += np.bincount(np.asarray(mm[o:o + sub]), minlength=256)
        i = np.arange(256); h = np.zeros(16, np.int64); np.add.at(h, i & 15, b); np.add.at(h, i >> 4, b); return h
    h = np.zeros(NSYM[kind], np.int64)
    for o in range(0, nbytes, sub): h += np.bincount(symbols(kind, np.asarray(mm[o:o + sub])), minlength=NSYM[kind])
    return h

def _enc(args):
    path, off, nbytes, kind, lut, counts = args
    raw = np.asarray(np.memmap(path, np.uint8, "r", offset=off, shape=(nbytes,)))
    ids = lut[symbols(kind, raw)]
    if counts.size == 1: return np.zeros(0, np.uint32)
    enc = constriction.stream.stack.AnsCoder(); enc.encode_reverse(ids, ans_model(counts))
    return enc.get_compressed().astype(np.uint32)

def _ver_ans(args):
    src, soff, snb, kind, dst, woff, nwords, nstates, sym_of_id, counts = args
    want = symbols(kind, np.asarray(np.memmap(src, np.uint8, "r", offset=soff, shape=(snb,))))
    if counts.size == 1:
        ids = np.zeros(nstates, np.int64)
    else:
        words = np.fromfile(dst, np.uint32, count=nwords, offset=woff)
        dec = constriction.stream.stack.AnsCoder(words); ids = dec.decode(ans_model(counts), nstates)
        if not dec.is_empty(): return False
    return bool(np.array_equal(sym_of_id[ids], want.astype(np.int64)))

def _ver_direct(args):
    src, soff, snb, kind, dst, poff, pnb, nstates, rule, tool = args
    raw = np.asarray(np.memmap(src, np.uint8, "r", offset=soff, shape=(snb,)))
    buf = np.fromfile(dst, np.uint8, count=pnb, offset=poff)
    st = T.unpack(buf.tobytes() if rule["state_bits"] != 16 else buf, nstates, rule["state_bits"])
    s, m, bad = T.decode_states(st, rule, tool)
    return bad == 0 and bool(np.array_equal(T.join_sign_mag(kind, s, m), raw))

# ---------------- reference decoder ----------------
def read_header(path):
    with open(path, "rb") as f:
        if f.read(8) != MAGIC: raise ValueError("not a .s64c file")
        n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n))

def dictionary(path, e):
    """-> (states uint64 per dictionary entry, counts uint64)"""
    d = e["dict"]; bits = e["rule"]["state_bits"]
    buf = np.fromfile(path, np.uint8, count=d["nbytes"], offset=d["offset"])
    st = T.unpack(buf.tobytes() if bits != 16 else buf, d["entries"], bits)
    cnt = np.fromfile(path, "<u8", count=d["entries"], offset=d["counts_offset"])
    return st, cnt

def iter_states(path, name, h=None):
    """Yield the tensor's states (uint64, packed layout of SPEC section 2) chunk by chunk, in tensor order."""
    h = h or read_header(path); e = h["tensors"][name]; bits = e["rule"]["state_bits"]
    if e["coding"] == "direct":
        for c in e["chunks"]:
            buf = np.fromfile(path, np.uint8, count=c["nbytes"], offset=c["offset"])
            yield T.unpack(buf.tobytes() if bits != 16 else buf, c["states"], bits)
        return
    st, cnt = dictionary(path, e); model = ans_model(cnt) if cnt.size > 1 else None
    for c in e["chunks"]:
        if model is None: ids = np.zeros(c["states"], np.int64)
        else: ids = constriction.stream.stack.AnsCoder(np.fromfile(path, np.uint32, count=c["words"], offset=c["offset"])).decode(model, c["states"])
        yield st[ids]

def sym_table(path, e, kind):
    """Decode the dictionary with the reference decoder (angle -> magnitude code -> bits) -> source symbol per id."""
    st, cnt = dictionary(path, e)
    s, m, bad = T.decode_states(st, e["rule"], T.TOOLS.index(e["tool"]))
    if bad: raise ValueError(f"illegal dictionary states: {bad}")
    return sign_mag_sym(kind, s, m), cnt

def verify(dst, src, ex):
    """Decode every tensor of dst from disk and compare to src bit for bit. -> {name: bool}"""
    h = read_header(dst); start, sh = T.read_st_header(src); res = {}
    for name, e in h["tensors"].items():
        kind = e["source_dtype"]; a, b = sh[name]["data_offsets"]; base = start + a; bpv = T.chunk_bytes(kind)
        tasks = []; so = 0
        if e["coding"] == "ans":
            syms, cnt = sym_table(dst, e, kind)
            if len(np.unique(syms)) != syms.size: res[name] = False; continue
            for c in e["chunks"]:
                nb = int(c["states"] * bpv); tasks.append((src, base + so, nb, kind, dst, c["offset"], c["words"], c["states"], syms, cnt)); so += nb
            fn = _ver_ans
        else:
            tc = T.TOOLS.index(e["tool"])
            for c in e["chunks"]:
                nb = int(c["states"] * bpv); tasks.append((src, base + so, nb, kind, dst, c["offset"], c["nbytes"], c["states"], e["rule"], tc)); so += nb
            fn = _ver_direct
        res[name] = so == b - a and all(ex.map(fn, tasks))
    return res

# ---------------- converter ----------------
def group_order(name):
    return (C.group_key(name), T.stream_order(name))

def convert(src, dst, workers=7, log=print):
    t0 = time.time(); start, h = T.read_st_header(src)
    names = sorted(h, key=group_order)
    index = {}; groups = []
    with ProcessPoolExecutor(workers) as ex:
        with open(dst, "wb") as f:
            f.write(b"\0" * RESERVE)
            for name in names:
                v = h[name]; a, b = v["data_offsets"]; kind = T.src_kind(name, v["dtype"])
                role, tool, shell = T.role_of(name); tc = T.TOOLS.index(tool); nb = b - a; off = start + a
                n = T.logical_count(kind, nb); bpv = T.chunk_bytes(kind)
                lab = C.group_label(C.group_key(name))
                if not groups or groups[-1]["group"] != lab: groups.append({"group": lab, "tensors": []})
                groups[-1]["tensors"].append(name)
                e = {"shape": v["shape"], "source_dtype": kind, "states": n, "role": role, "tool": tool, "shell": shell,
                     "frp": C.frp_stage(name), "group": lab}
                if kind.startswith("mxfp4"):
                    e["block_scale"] = {"tensor": name + "_scale", "block": 32, "order": "element 2i = low nibble"}
                coding = "direct"
                if kind in NSYM:
                    hist = sum(ex.map(_hist, [(src, off + o, min(HIST_BYTES, nb - o), kind) for o in range(0, nb, HIST_BYTES)]))
                    present = np.nonzero(hist)[0]; sg, mg = sym_sign_mag(kind, present); nzm = mg[mg != 0]
                    rule = T.make_rule(kind, int(nzm.min()) if nzm.size else 0, int(nzm.max()) if nzm.size else 0, tool)
                    st = T.encode_states(tc, rule, sg, mg); order = np.argsort(st, kind="stable")
                    dstates, dsym = st[order], present[order]; counts = hist[dsym].astype(np.uint64); K = dsym.size
                    est = C.entropy_bits(counts.astype(np.float64)) + K * (rule["state_bits"] + 64)
                    if K <= MAX_DICT and est < n * rule["state_bits"]: coding = "ans"
                if coding == "ans":
                    dbytes = _pack_all(dstates, rule["state_bits"]); pos = _align(f); f.write(dbytes)
                    cpos = _align(f); f.write(counts.astype("<u8").tobytes())
                    lut = np.full(NSYM[kind], -1, np.int32); lut[dsym] = np.arange(K, dtype=np.int32)
                    step = int(ANS_CHUNK * bpv)
                    tasks = [(src, off + o, min(step, nb - o), kind, lut, counts) for o in range(0, nb, step)]
                    spos = _align(f); chunks = []; o = 0
                    for words in _imap(ex, _enc, tasks):
                        st_n = int(tasks[len(chunks)][2] / bpv)
                        chunks.append({"states": st_n, "offset": f.tell(), "words": int(words.size)}); f.write(words.astype("<u4").tobytes())
                    e.update({"coding": "ans", "rule": rule, "dict": {"entries": int(K), "offset": pos, "nbytes": len(dbytes),
                              "counts_offset": cpos}, "chunk_states": ANS_CHUNK, "chunks": chunks, "offset": pos, "nbytes": f.tell() - pos})
                    kinds = ((dstates >> np.uint64(rule["angle_bits"])) & np.uint64(3)).astype(np.int64)
                    kc = np.bincount(kinds, weights=counts.astype(np.float64), minlength=4)
                else:
                    step = T.CHUNK * bpv if kind != "mxfp4_e2m1" else T.CHUNK // 2
                    step = int(step); sl = [(o, min(step, nb - o)) for o in range(0, nb, step)]
                    mm = list(ex.map(T._scan, [(src, start, a + o, a + o + l, kind) for o, l in sl]))
                    nz = [x for x in mm if x[1] > 0]
                    rule = T.make_rule(kind, min(x[0] for x in nz) if nz else 0, max(x[1] for x in nz) if nz else 0, tool)
                    bits = rule["state_bits"]; pos = _align(f); total = T.packed_len(n, bits)
                    f.flush(); f.truncate(pos + total)
                    chunks = []; tasks = []; po = pos
                    for o, l in sl:
                        ns = int(l / bpv); pl = T.packed_len(ns, bits)
                        tasks.append((src, start, a + o, a + o + l, kind, dst, po, po + pl, tc, rule, 0)); chunks.append({"states": ns, "offset": po, "nbytes": pl}); po += pl
                    rs = list(ex.map(T._work, tasks))
                    if not all(r["exact"] and r["illegal"] == 0 for r in rs): raise RuntimeError(f"{name}: direct coding not exact")
                    f.seek(pos + total)
                    kc = np.sum([r["kinds"] for r in rs], axis=0)
                    e.update({"coding": "direct", "rule": rule, "chunks": chunks, "offset": pos, "nbytes": total})
                e["kind_counts"] = dict(zip(["d", "d-", "d+", "db"], [int(x) for x in kc]))
                index[name] = e
                log(f"  {name:56s} {kind:10s} {lab:22s} {e['coding']:6s} {nb/1e6:10.1f} MB -> {e['nbytes']/1e6:10.1f} MB")
            end = f.tell()
        hdr = {"format": "shell64-rvs-condensed", "version": VERSION, "profile": "exact", "source": os.path.basename(src),
               "spec": "tools/transmute/SPEC.md section 10", "body_offset": RESERVE, "file_size": end,
               "ans": {"library": "constriction", "coder": "stream.stack.AnsCoder (rANS, 32-bit words, encode_reverse)",
                       "model": "stream.model.Categorical(counts / sum(counts), perfect=False)", "chunk_states": ANS_CHUNK},
               "groups": groups, "order": "tool (m p e h s k r) -> shell (GEO MAR AERO) -> FRP (Foundation Reflex Performance) -> stream order",
               "role_map": [list(x) for x in T.ROLE_MAP], "shell_bands": T.SHELL_BANDS, "tensors": index}
        def write_header(hd):
            js = json.dumps(hd, separators=(",", ":")).encode()
            if 16 + len(js) > RESERVE: raise RuntimeError("header larger than reserved region")
            with open(dst, "r+b") as f: f.seek(0); f.write(MAGIC + struct.pack("<Q", len(js)) + js + b" " * (RESERVE - 16 - len(js)))
        write_header(hdr)
        t1 = time.time(); res = verify(dst, src, ex)
        for k, ok in res.items(): index[k]["verified_exact"] = bool(ok)
        write_header(hdr)
    st = {"seconds_convert": round(t1 - t0, 1), "seconds_verify": round(time.time() - t1, 1), "src_bytes": os.path.getsize(src),
          "dst_bytes": os.path.getsize(dst), "tensors": len(index), "states": int(sum(e["states"] for e in index.values())),
          "all_exact": all(res.values()), "not_exact": [k for k, ok in res.items() if not ok],
          "codings": {k: e["coding"] for k, e in index.items()},
          "tool_borrowing_tensors": {k: e["rule"]["tools"] for k, e in index.items() if len(e["rule"].get("tools", [])) > 1}}
    return hdr, st

if __name__ == "__main__":
    hdr, st = convert(sys.argv[1], sys.argv[2], workers=int(sys.argv[3]) if len(sys.argv) > 3 else 7)
    print(json.dumps(st, indent=1))
