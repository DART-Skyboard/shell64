#!/usr/bin/env python3
"""Shell 64 Transmutation: safetensors weights -> Shell 64 Reflex Variable State (RVS) index (.s64).

Every logical weight (data point) is REPLACED by one packed Tool Radian state
    <tool>[f]<kind><angle>      (scripts/ash/ash-radian.js grammar, |angle| <= 45 deg)
packed as  tool(3) | field(1) | kind(2) | angle(angleBits)  exactly as shell64.dartmeadow.com sizes it.
No raw float bytes or value tables are written. The header holds only the index (names, shapes,
tool/shell, angle rule). See SPEC.md. The reference decoder here exists for verification only.
"""
import hashlib, json, math, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

MAGIC = b"S64RVS\x00\x01"
VERSION = 1
ALIGN = 64
TOOLS = "mpehskr"                       # code = index: m=0 p=1 e=2 h=3 s=4 k=5 r=6
KINDS = {0: "d", 1: "d-", 2: "d+", 3: "db"}   # d = neutral(+0), d- negative, d+ positive (can build), db = both (signed zero)
MAXPREC_LEGAL = 6                       # ash-radian MAXPREC: the documented limit. Never exceeded.
KIND_FIELD_BANDS = 4                    # refinement bands per tool letter from kind (d+/d- vs db) x field (f): no new letters

class PrecisionLimit(Exception):
    """A tensor cannot be encoded one-to-one inside the documented grammar (|angle| <= 45 at <= 6 decimals)."""
CHUNK = 1 << 22                         # states per work item (multiple of 8)

# ---------------- tool / shell mapping (editable; copied into every header) ----------------
# Tools follow the Ariel NPU cryptology shells (radicaldeepscale.com/ariel-npu.html), outside to inside:
#   Maze pathfinds (root hierarchy) · Puzzle fits a pattern · Envelope allocates and wraps · Hammer builds ·
#   Stick branches · Knife separates an edge · Scissors terminates and hands the result inward.
# Buoyancy shells are the FRP stages: Foundation = GEO (geological), Reflex = MAR (maritime), Performance = AERO (aerospace).
# "The data does not skip ahead of foundation": the shell is assigned by depth through the network (see shell_of).
ROLE_MAP = [
    # (substring test, role, tool)
    ("tok_embeddings",              "embedding",        "e"),   # allocates and wraps each token into the stream
    ("output.weight",               "lm_head",          "r"),   # terminates the pass and hands the result back
    ("_proj_scale",                 "mxfp4_block_scale","k"),   # separates the edge of each 32-value block (exponent family)
    ("gate_kernel",                 "router",           "s"),   # branches each token to its experts
    ("router_bias",                 "router",           "s"),
    ("attention.wqkv",              "attention",        "p"),   # fits query/key patterns
    ("attention.wo",                "attention",        "p"),
    ("residual.scale",              "residual_blend",   "r"),   # terminates a branch and hands it inward to the stream
    ("norm",                        "norm",             "m"),   # pathfinding root: sets the scale every order runs on
    ("shared_",                     "shared_expert",    "h"),   # builds
    ("feed_forward.up_proj",        "routed_expert",    "h"),
    ("feed_forward.down_proj",      "routed_expert",    "h"),
    ("feed_forward.up.weight",      "dense_ffn",        "h"),
    ("feed_forward.down.weight",    "dense_ffn",        "h"),
]
NUM_LAYERS = 64
SHELL_BANDS = [(0, 21, "GEO"), (22, 42, "MAR"), (43, 63, "AERO")]   # Foundation, Reflex, Performance by layer depth

def layer_of(name):
    if name.startswith("layers."): return int(name.split(".")[1])
    return -1 if "tok_embeddings" in name else NUM_LAYERS          # embeddings before layer 0; final norm/output after the last

def shell_of(name):
    L = layer_of(name)
    if L < 0: return "GEO"
    if L >= NUM_LAYERS: return "AERO"
    return next(s for a, b, s in SHELL_BANDS if a <= L <= b)

def role_of(name):
    for sub, role, tool in ROLE_MAP:
        if sub in name:
            return role, tool, shell_of(name)
    return "other", "m", shell_of(name)

def stream_order(name):
    """Tensor order in the index and the stream: by depth (foundation first), then Natural Tool order m p e h s k r."""
    return (layer_of(name), TOOLS.index(role_of(name)[1]), name)

# ---------------- source dtypes -> (sign, magnitude code) ----------------
def src_kind(name, dtype):
    if dtype == "U8":
        return "e8m0" if name.endswith("_scale") else "mxfp4_e2m1"
    return {"BF16": "bf16", "F32": "f32"}[dtype]

def split_sign_mag(kind, raw):
    """raw: uint8 byte view of the tensor bytes. Returns (sign uint8, mag uint64) per logical value."""
    if kind == "bf16":
        x = raw.view(np.uint16); return (x >> 15).astype(np.uint8), (x & 0x7FFF).astype(np.uint64)
    if kind == "f32":
        x = raw.view(np.uint32); return (x >> 31).astype(np.uint8), (x & 0x7FFFFFFF).astype(np.uint64)
    if kind == "e8m0":                     # every code is a nonzero power of two 2^(e-127); 255 = NaN
        return np.zeros(raw.size, np.uint8), raw.astype(np.uint64) + 1
    if kind == "mxfp4_e2m1":               # two values per byte, element 2i = low nibble, 2i+1 = high nibble
        n = np.empty(raw.size * 2, np.uint8); n[0::2] = raw & 15; n[1::2] = raw >> 4
        return (n >> 3), (n & 7).astype(np.uint64)
    raise ValueError(kind)

def join_sign_mag(kind, sign, mag):
    """Inverse of split_sign_mag -> source bytes (verification only)."""
    if kind == "bf16":  return ((sign.astype(np.uint16) << 15) | mag.astype(np.uint16)).view(np.uint8)
    if kind == "f32":   return ((sign.astype(np.uint32) << 31) | mag.astype(np.uint32)).view(np.uint8)
    if kind == "e8m0":  return (mag - 1).astype(np.uint8)
    if kind == "mxfp4_e2m1":
        n = ((sign << 3) | mag.astype(np.uint8)).astype(np.uint8); return (n[0::2] | (n[1::2] << 4)).astype(np.uint8)
    raise ValueError(kind)

def logical_count(kind, nbytes):
    return {"bf16": nbytes // 2, "f32": nbytes // 4, "e8m0": nbytes, "mxfp4_e2m1": nbytes * 2}[kind]

# ---------------- angle rule ----------------
def angle_bits(prec):
    return math.ceil(math.log2(2 * 45 * 10 ** prec + 1))

def make_rule(kind, mag_min, mag_max, tool="m"):
    """Rule: nonzero magnitude code c -> angle units, signed by kind. Zero -> angle 0 with kind d (+0) or db (-0).
    Single band (span <= 45*10^6): units = (c - base + 1) * step at the fewest decimals that fit (step spreads codes over +-45).
    Refinement bands (F32 only in practice): prec 6, step 1, counted from the TOP magnitude down, so band 0 holds the
    largest values and each band's largest value sits at 45.000000:
        r = top - c;  band = r // 45,000,000;  units = 45,000,000 - r % 45,000,000
    The kind and field select the band inside one tool letter:
        band 0: d+ / d-     band 1: db / db-     band 2: f d+ / f d-     band 3: f db / f db-
    Only a tensor needing more than 4 bands continues into the next tool letter(s) in Natural Tool order (bands 4-7, ...).
    That is documented per tensor in rule["tools"]. One-to-one by construction."""
    if kind == "mxfp4_e2m1": base, top = 1, 7          # fixed ladder: 7 levels x 6.4 deg = 44.8 (= ash-radian fromRecord)
    elif kind == "e8m0":     base, top = 1, 256
    else:                    base, top = (int(mag_min), int(mag_max)) if mag_max > 0 else (1, 1)
    span = top - base + 1
    L = 45 * 10 ** MAXPREC_LEGAL
    tools = [tool]
    if span <= L:
        prec = next(p for p in range(1, MAXPREC_LEGAL + 1) if span <= 45 * 10 ** p)
        step, bands = (45 * 10 ** prec) // span, 1
    else:
        bands = -(-span // L)
        need_tools = -(-bands // KIND_FIELD_BANDS)
        if need_tools > len(TOOLS):
            raise PrecisionLimit(f"{kind}: {span} magnitude codes in span need {bands} bands; 7 tools x {KIND_FIELD_BANDS} give {7 * KIND_FIELD_BANDS}")
        i = TOOLS.index(tool); tools = [TOOLS[(i + j) % 7] for j in range(need_tools)]
        prec, step = MAXPREC_LEGAL, 1
    ab = angle_bits(prec)
    return {"base": base, "top": top, "step": step, "prec": prec, "bands": bands, "tools": tools,
            "angle_bits": ab, "state_bits": 3 + 1 + 2 + ab}

def encode_states(tool_code, rule, sign, mag):
    lim = 45 * 10 ** rule["prec"]
    nz = mag != 0
    neg = sign.astype(bool)
    ab = rule["angle_bits"]
    if rule.get("bands", 1) == 1:
        units = np.where(nz, (mag.astype(np.int64) - rule["base"] + 1) * rule["step"], 0)
        kind = np.where(nz, np.where(neg, 1, 2), np.where(neg, 3, 0)).astype(np.uint64)
        field = np.zeros(mag.shape, np.uint64)
        tool = np.full(mag.shape, tool_code, np.uint64)
    else:
        r = np.where(nz, rule["top"] - mag.astype(np.int64), 0)
        band = r // lim
        units = np.where(nz, lim - r % lim, 0)
        kb = band % KIND_FIELD_BANDS
        kind = np.where(nz, np.where(kb & 1, 3, np.where(neg, 1, 2)), np.where(neg, 3, 0)).astype(np.uint64)
        field = np.where(nz, kb >> 1, 0).astype(np.uint64)
        tcodes = np.array([TOOLS.index(t) for t in rule["tools"]], np.uint64)
        tool = np.where(nz, tcodes[band // KIND_FIELD_BANDS], tcodes[0]).astype(np.uint64)
    ang = (lim + np.where(nz & neg, -units, units)).astype(np.uint64)
    return (tool << np.uint64(ab + 3)) | (field << np.uint64(ab + 2)) | (kind << np.uint64(ab)) | ang

def decode_states(states, rule, tool_code):
    """Reference decoder (verification only): angle -> number, path chosen by tool, kind and field. Returns (sign, mag, n_illegal)."""
    ab = np.uint64(rule["angle_bits"]); lim = 45 * 10 ** rule["prec"]; bands = rule.get("bands", 1)
    tool = ((states >> (ab + np.uint64(3))) & np.uint64(7)).astype(np.int64)
    field = ((states >> (ab + np.uint64(2))) & np.uint64(1)).astype(np.int64)
    kind = ((states >> ab) & np.uint64(3)).astype(np.int64)
    ang = (states & ((np.uint64(1) << ab) - np.uint64(1))).astype(np.int64) - lim
    units = np.abs(ang)
    zero = (kind == 0) | ((kind == 3) & (ang == 0))
    bad = (units > lim)
    bad |= (kind == 0) & (ang != 0)
    bad |= (kind == 1) & (ang >= 0)
    bad |= (kind == 2) & (ang <= 0)
    bad |= zero & ((field != 0) | (tool != tool_code))
    if bands == 1:
        bad |= (tool != tool_code) | (field != 0) | ((kind == 3) & (ang != 0))
        bad |= (units % rule["step"]) != 0
        mag = np.where(units > 0, units // rule["step"] + rule["base"] - 1, 0)
        sign = ((kind == 1) | (kind == 3)).astype(np.uint8)
    else:
        tl = rule.get("tools", [TOOLS[tool_code]]); tix = np.full(8, -1, np.int64)
        for j, t in enumerate(tl): tix[TOOLS.index(t)] = j
        ti = tix[tool]
        bad |= ti < 0
        band = KIND_FIELD_BANDS * np.maximum(ti, 0) + (kind == 3).astype(np.int64) + 2 * field
        bad |= ~zero & (band >= bands)
        mag = np.where(zero, 0, rule["top"] - (band * lim + lim - units))
        bad |= ~zero & (mag < rule["base"])
        sign = np.where(zero, (kind == 3), (ang < 0)).astype(np.uint8)
    return sign, mag.astype(np.uint64), int(bad.sum())

def state_text(tool_code, kind, ang, prec, field=False):
    """Human form per ash-radian format(): hd+44.8, hd-6.4, hd0.0 (+0), hdb0.0 (-0), mdb-12.000001, mfd+3.000000."""
    u = 10 ** prec; a = abs(ang)
    k = KINDS[kind] + ("-" if kind == 3 and ang < 0 else "")
    return TOOLS[tool_code] + ("f" if field else "") + k + "%d.%0*d" % (a // u, prec, a % u)

def states_to_text(states, rule):
    ab = rule["angle_bits"]; lim = 45 * 10 ** rule["prec"]; out = []
    for s in np.asarray(states, np.uint64).tolist():
        tool = (s >> (ab + 3)) & 7; field = (s >> (ab + 2)) & 1; kind = (s >> ab) & 3; ang = (s & ((1 << ab) - 1)) - lim
        out.append(state_text(tool, kind, ang, rule["prec"], bool(field)))
    return out

# ---------------- bit packing (MSB-first state, little-endian bit stream) ----------------
def pack(states, bits):
    if bits == 16: return states.astype(np.uint16).view(np.uint8)
    n = states.size; assert n % 8 == 0
    out = np.zeros(n * bits // 8 + 8, np.uint8)
    o = np.arange(n, dtype=np.uint64) * np.uint64(bits)
    byte = (o >> np.uint64(3)).astype(np.int64); w = states << (o & np.uint64(7))
    span = (bits + 7 + 7) // 8
    for par in (0, 1):                     # states two apart never share a byte when bits >= 8
        b = byte[par::2]; ww = w[par::2]
        for k in range(span):
            out[b + k] |= ((ww >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out[: n * bits // 8]

def unpack(buf, n, bits):
    if bits == 16: return np.frombuffer(buf, np.uint16, n).astype(np.uint64)
    pad = np.zeros(len(buf) + 8, np.uint8); pad[: len(buf)] = np.frombuffer(buf, np.uint8)
    o = np.arange(n, dtype=np.uint64) * np.uint64(bits)
    byte = (o >> np.uint64(3)).astype(np.int64); w = np.zeros(n, np.uint64)
    for k in range((bits + 14) // 8):
        w |= pad[byte + k].astype(np.uint64) << np.uint64(8 * k)
    return (w >> (o & np.uint64(7))) & ((np.uint64(1) << np.uint64(bits)) - np.uint64(1))

def packed_len(n, bits): return (n * bits + 7) // 8

# ---------------- safetensors reading ----------------
def read_st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    h.pop("__metadata__", None); return 8 + n, h

def chunk_bytes(kind):
    return {"bf16": 2, "f32": 4, "e8m0": 1, "mxfp4_e2m1": 0.5}[kind]

def _scan(args):
    path, start, a, b, kind = args
    raw = np.memmap(path, np.uint8, "r", offset=start + a, shape=(b - a,))
    s, m = split_sign_mag(kind, np.asarray(raw)); nzm = m[m != 0]
    return (int(nzm.min()), int(nzm.max())) if nzm.size else (0, 0)

def _work(args):
    (src, start, sa, sb, kind, out, oa, ob, tool, rule, first_state) = args
    raw = np.asarray(np.memmap(src, np.uint8, "r", offset=start + sa, shape=(sb - sa,)))
    sign, mag = split_sign_mag(kind, raw)
    st = encode_states(tool, rule, sign, mag)
    nst = st.size; padn = (-nst) % 8
    stp = np.concatenate([st, np.zeros(padn, np.uint64)]) if padn else st
    packed = pack(stp, rule["state_bits"])[: packed_len(nst, rule["state_bits"])]
    assert packed.size == ob - oa, (packed.size, oa, ob)
    o = np.memmap(out, np.uint8, "r+", offset=oa, shape=(ob - oa,)); o[:] = packed; o.flush(); del o
    # verify: read back from disk, decode with the reference decoder, compare to source bit for bit
    back = np.asarray(np.memmap(out, np.uint8, "r", offset=oa, shape=(ob - oa,)))
    st2 = unpack(back.tobytes() if rule["state_bits"] != 16 else back, nst, rule["state_bits"])
    s2, m2, bad = decode_states(st2, rule, tool)
    exact = bool(np.array_equal(join_sign_mag(kind, s2, m2), raw))
    # kind counts and signed-unit sum for the tensor field state
    k = ((st >> np.uint64(rule["angle_bits"])) & np.uint64(3)).astype(np.int64)
    ang = (st & ((np.uint64(1) << np.uint64(rule["angle_bits"])) - np.uint64(1))).astype(np.int64) - 45 * 10 ** rule["prec"]
    return {"exact": exact, "illegal": bad, "n": int(nst), "kinds": np.bincount(k, minlength=4).tolist(), "sum": int(ang.sum())}

def convert(src, dst, workers=6, log=print):
    t0 = time.time(); start, h = read_st_header(src)
    names = sorted(h, key=stream_order)
    index, tasks, off, blocked = {}, [], 0, []
    plan = []
    with ProcessPoolExecutor(workers) as ex:
        for name in names:
            v = h[name]; a, b = v["data_offsets"]; kind = src_kind(name, v["dtype"])
            role, tool, shell = role_of(name)
            if kind in ("bf16", "f32"):
                step_b = int(CHUNK * chunk_bytes(kind)); parts = [(src, start, x, min(b, x + step_b), kind) for x in range(a, b, step_b)]
                mm = list(ex.map(_scan, parts)); mins = [x for x, y in mm if y > 0]
                try:
                    rule = make_rule(kind, min(mins) if mins else 0, max(y for _, y in mm), tool)
                except PrecisionLimit as e:
                    blocked.append(f"{name}: {e}"); continue
            else:
                rule = make_rule(kind, 0, 0, tool)
            n = logical_count(kind, b - a)
            shape = list(v["shape"])
            if kind == "mxfp4_e2m1": shape = shape[:-1] + [shape[-1] * 2]
            nbytes = packed_len(n, rule["state_bits"])
            off = (off + ALIGN - 1) // ALIGN * ALIGN
            entry = {"shape": shape, "source_dtype": kind, "states": n, "role": role, "tool": tool, "shell": shell,
                     "rule": rule, "offset": off, "nbytes": nbytes}
            if kind == "mxfp4_e2m1": entry["block_scale"] = {"tensor": name + "_scale", "block": 32, "order": "element 2i = low nibble"}
            index[name] = entry
            step_s = CHUNK; bpv = chunk_bytes(kind)
            for s0 in range(0, n, step_s):
                s1 = min(n, s0 + step_s)
                sa = a + int(s0 * bpv); sb = a + int(s1 * bpv)
                oa = off + s0 * rule["state_bits"] // 8; ob = off + packed_len(s1, rule["state_bits"]) if s1 == n else off + s1 * rule["state_bits"] // 8
                plan.append((name, (src, start, sa, sb, kind, dst, None, None, TOOLS.index(tool), rule, s0), oa, ob))
            off += nbytes
        if blocked:
            raise PrecisionLimit("not exact inside the grammar, nothing written:\n  " + "\n  ".join(blocked))
        header = {"format": "shell64-rvs", "version": VERSION, "grammar": "<tool>[f]<kind><angle>",
                  "packing": "tool(3)|field(1)|kind(2)|angle(angleBits), MSB-first per state, little-endian bit stream, angle stored as angle+45*10^prec",
                  "tools": {c: n for c, n in zip(TOOLS, ["Maze", "Puzzle", "Envelope", "Hammer", "Stick", "Knife", "Scissors"])},
                  "kinds": {"0": "d (zero, +)", "1": "d- (negative)", "2": "d+ (positive, can build)", "3": "db (zero, -: both)"},
                  "role_map": [{"match": s, "role": r, "tool": t} for s, r, t in ROLE_MAP], "shell_bands": [{"layers": [a, b], "shell": s} for a, b, s in SHELL_BANDS], "order": "layer depth, then tool order m p e h s k r",
                  "source": os.path.basename(src), "tensors": index}
        hj = json.dumps(header, separators=(",", ":")).encode()
        # body offsets are relative to body start; body starts after magic+len+header, aligned
        body0 = (16 + len(hj) + 4096 + ALIGN - 1) // ALIGN * ALIGN   # leave 4 KB slack for final stats
        total = body0 + off
        with open(dst, "wb") as f: f.truncate(total)
        jobs = []
        for name, t, oa, ob in plan:
            t = list(t); t[6] = body0 + oa; t[7] = body0 + ob; jobs.append((name, tuple(t)))
        res = {}
        for (name, _), r in zip(jobs, ex.map(_work, [j for _, j in jobs])):
            q = res.setdefault(name, {"exact": True, "illegal": 0, "n": 0, "kinds": [0, 0, 0, 0], "sum": 0})
            q["exact"] &= r["exact"]; q["illegal"] += r["illegal"]; q["n"] += r["n"]; q["sum"] += r["sum"]
            q["kinds"] = [x + y for x, y in zip(q["kinds"], r["kinds"])]
    # tensor field state = mean of member angles (ash-radian fieldState)
    for name, q in res.items():
        e = index[name]; prec = e["rule"]["prec"]; m = int(math.trunc(q["sum"] / max(1, q["n"])))
        kinds = q["kinds"]; both = kinds[3] or (kinds[1] and kinds[2])
        kd = 3 if both else (1 if kinds[1] else 2 if kinds[2] else 0)
        u = 10 ** prec; mag = abs(m)
        e["field_state"] = e["tool"] + "f" + {0: "d", 1: "d-", 2: "d+", 3: "db"}[kd] + ("-" if kd == 3 and m < 0 else "") + "%d.%0*d" % (mag // u, prec, mag % u)
        e["kind_counts"] = {"d": kinds[0], "d-": kinds[1], "d+": kinds[2], "db": kinds[3]}
        e["verified_exact"] = bool(q["exact"] and q["illegal"] == 0)
    header["body_offset"] = body0
    hj = json.dumps(header, separators=(",", ":")).encode()
    assert 16 + len(hj) <= body0, "header slack exceeded"
    with open(dst, "r+b") as f:
        f.write(MAGIC); f.write(struct.pack("<Q", len(hj))); f.write(hj); f.write(b" " * (body0 - 16 - len(hj)))
    stats = {"seconds": round(time.time() - t0, 1), "src_bytes": os.path.getsize(src), "dst_bytes": os.path.getsize(dst),
             "tensors": len(index), "states": sum(q["n"] for q in res.values()),
             "all_exact": all(e["verified_exact"] for e in index.values()),
             "illegal_states": sum(q["illegal"] for q in res.values()),
             "banded_tensors": [k for k, e in index.items() if e["rule"].get("bands", 1) > 1],
             "tool_borrowing_tensors": {k: e["rule"]["tools"] for k, e in index.items() if len(e["rule"].get("tools", [])) > 1}}
    return header, stats

def read_header(path):
    with open(path, "rb") as f:
        assert f.read(8) == MAGIC; n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n))

def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b: break
            h.update(b)
    return h.hexdigest()

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    hdr, st = convert(src, dst, workers=int(os.environ.get("S64_WORKERS", "6")))
    print(json.dumps(st, indent=1))
