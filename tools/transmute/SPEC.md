# Shell 64 Transmutation: weights to Reflex Variable State (RVS) index

Version 1 of the `.s64` file. It converts a third-party open-weight model (safetensors) into the Shell 64 index that LEATR reads.
This is the "Third Party Model Weight Conversions to RVS" transmutation from the Shell 64 notes. Nothing converts back to weights,
because LEATR is the target runtime.

## 1. The rule

Every logical weight (data point) is **replaced** by exactly one Tool Radian state. The grammar is exactly the documented one, from
`leatr-ash/Training/radian/SPEC.md`, `scripts/ash/ash-radian.js` and shell64.dartmeadow.com:

```
<tool>[f]<kind><angle>     tool m p e h s k r · f = field · kind d- d+ db d · |angle| <= 45.0° · 1 to 6 decimal places
```

The output is "a whole new looking file but the same data". It holds **no raw float/decimal weight values, no original bytes and no value
tables**. The header holds only the index: tensor names, shapes, tool and shell assignment, and each tensor's angle rule (a handful of integers).
No new letters, fields or per-weight extras are used. If a tensor cannot be encoded exactly inside these limits, the converter **refuses**,
writes nothing, and reports the tensor. It never extends the grammar and never rounds.

## 2. Packed layout (the site's "Shell 64 index")

Each state is packed as `tool(3) | field(1) | kind(2) | angle(angleBits)`. The site's `app.js` uses the same formula:
`angleBits = ceil(log2(2·45·10^prec + 1))`. That gives 16 bits at 1 decimal, 20 at 2, 23 at 3, 26 at 4 and 33 at 6.

| field | bits | codes |
|---|---|---|
| tool | 3 | m=0 Maze, p=1 Puzzle, e=2 Envelope, h=3 Hammer/Rock, s=4 Stick, k=5 Knife, r=6 Scissors |
| field | 1 | 0 = single data point (every weight). 1 = field, used only for the per-tensor field state in the header (the mean of its members, as in ash-radian `fieldState`) |
| kind | 2 | 0 = `d` (neutral, +0), 1 = `d-` (negative data point), 2 = `d+` (positive, can build), 3 = `db` (both, used for −0 so that the two zeros stay distinct) |
| angle | angleBits | signed angle in units of 10^-prec degree, stored as `angle + 45·10^prec` |

Within each state the bits are MSB-first, with the tool on top. States are concatenated into a little-endian bit stream: state *i* occupies bits
`[i·B, (i+1)·B)`. 16-bit states are therefore just little-endian uint16.

## 3. File format

```
offset 0   8 bytes   magic: ASCII "S64RVS" then bytes 0x00 0x01
offset 8   8 bytes   uint64 LE: header length H
offset 16  H bytes   UTF-8 JSON header (space-padded up to body_offset)
body_offset          packed state streams, one per tensor, at body_offset + tensors[name].offset (64-byte aligned)
```

Each tensor entry in the header looks like this:

```json
"layers.1.feed_forward.up_proj": {
  "shape": [256, 4096, 8192], "source_dtype": "mxfp4_e2m1", "states": 8589934592,
  "role": "routed_expert", "tool": "h", "shell": "GEO",
  "rule": {"base": 1, "top": 7, "step": 64, "prec": 1, "angle_bits": 10, "state_bits": 16},
  "offset": 0, "nbytes": 17179869184,
  "block_scale": {"tensor": "layers.1.feed_forward.up_proj_scale", "block": 32, "order": "element 2i = low nibble"},
  "field_state": "hfdb0.0", "kind_counts": {"d": 0, "d-": 0, "d+": 0, "db": 0}, "verified_exact": true }
```

The header also carries `role_map`, `shell_bands` and `order`, so the mapping can change without re-deriving angles. A finished set of
shards gets `shell64/index.json` (tensor → .s64 file, plus the manifest with SHA-256 and Xet hash per file).

## 4. The angle rule (one-to-one, exact)

Every source value splits into a **sign** and a **magnitude code** *c*. The code is the value's own bit pattern without its sign bit, so it
rises with |value|:

| source dtype | sign | magnitude code c | rule |
|---|---|---|---|
| `mxfp4_e2m1` (expert weights, 2 per byte) | nibble bit 3 | nibble bits 0–2 (0, 0.5, 1, 1.5, 2, 3, 4, 6) | fixed: base 1, top 7, prec 1, step 64 → 6.4° … 44.8° |
| `e8m0` (MXFP4 block scales, 2^(e−127)) | always + | e + 1 (1 … 256; every scale is nonzero) | fixed: base 1, top 256, prec 1, step 1 → 0.1° … 25.6° |
| `bf16` | bit 15 | bits 0–14 | per tensor: base = min nonzero c, top = max c |
| `f32` | bit 31 | bits 0–30 | per tensor: base = min nonzero c, top = max c |

For each tensor: `span = top − base + 1`, `prec` = the fewest decimals with `span ≤ 45·10^prec`, and
`step = floor(45·10^prec / span)`. This spreads the tensor's codes over the whole ±45°, the notes' proportional angle.

* nonzero c → `units = (c − base + 1)·step`, giving `d+` with +units or `d-` with −units
* +0 → `d0.0` · −0 → `db0.0`

The MXFP4 ladder matches ash-radian's own Shell 64 bridge, `fromRecord`: "7 levels x 6.4 deg = 44.8 <= 45.0". Nibbles map as
`0→hd0.0, 1→hd+6.4, 7→hd+44.8, 8→hdb0.0, 9→hd-6.4, 15→hd-44.8`.

`c → units` is strictly increasing and the kind carries the sign, so distinct source values always give distinct states. The decode for a
multiplier is simply angle → number: `c = |angle|/step + base − 1`, sign from the kind, then the dtype's own definition. For MXFP4 the
nibble value is multiplied by its block's 2^(e−127), which is decoded from that block's own Knife state. The MXFP4 ladder and the
E8M0/BF16/F32 bit layouts are format definitions, not per-model value tables.

### Where the documented limits stop exactness (status: blocked, reported)

Six decimals give 45,000,000 angle steps per sign. That always covers MXFP4 (7), E8M0 (256) and BF16 (≤ 32,767 codes; measured prec 2–3).
It does **not** cover most of Ergo's real **F32** tensors. A full-precision F32 tensor spanning *k* binary exponents has about *k*·2^23 codes,
so only *k* ≤ 5 fits. Measured:

* `q_norm`/`k_norm` (5–6 exponents) fit at 6 decimals.
* Every other norm, the residual blends, `router_bias`, `expert_output_norm.scale` and `tok_embeddings` span 10–26 exponents.
  They need 7 decimals, and the converter refuses them.

Ergo has 703 F32 tensors (2.28 B values, 9.1 GB, 1.5 % of the bytes), but they include every norm and the embedding table. The options
are for Justin to choose. None is implemented without his decision:

1. **Round those F32 tensors to the grammar** (6 decimals). This drops about 2–3 low mantissa bits; relative error ≤ about 2^-21 (5e-7). Still
   about 100× finer than BF16, but not exact.
2. **Store them as BF16-precision first** (a 16-bit truncation, the precision the rest of the model already runs at). That is coarser than option 1, and also lossy.
3. **Let the tool or kind refine the angle**, as his rule permits ("the tool and kind can refine the angle's meaning"): for these tensors,
   d+/db and d-/db- become two bands per sign, and the tool letter becomes a band index. That keeps everything inside the grammar and
   exact, but the tool would no longer name the tensor's role for those weights.

## 5. Tool and shell mapping (default; editable)

The tools follow the **Ariel NPU** cryptology shells (radicaldeepscale.com/ariel-npu.html, part RD-ARIEL-NPU-001), outside to inside:
"Maze pathfinds. Puzzle fits a pattern. Envelope allocates and wraps. Hammer builds. Stick branches. Knife separates an edge. Scissors
terminates and hands the result inward."

| role | tensors | tool | why |
|---|---|---|---|
| norm | *_norm, *norm.scale, final norm | m Maze | pathfinding root hierarchy; sets the scale every order runs on |
| attention | wqkv, wo | p Puzzle | fits a pattern (query to key) |
| embedding | tok_embeddings | e Envelope | allocates and wraps each token into the stream; letters are Envelope in the seed table |
| routed / shared experts, dense FFN | up_proj, down_proj, shared_*, up/down | h Hammer | builds |
| router | gate_kernel, router_bias | s Stick | branches each token to its experts |
| MXFP4 block scales | *_proj_scale | k Knife | separates the edge of each 32-value block; a pure exponent (2^(e−127)), the "square" family (square/exponent/radical) |
| residual blends, lm_head | post_*_residual.scale, output | r Scissors | terminates a branch (or the pass) and hands the result inward |

**Shells** are the FRP stages in the NPU's own order: "Foundation comes first, then reflex, then performance … geological, maritime,
aerospace. The data does not skip ahead of foundation." The shell is set by depth: embeddings and layers 0–21 are GEO (Foundation),
layers 22–42 are MAR (Reflex), and layers 43–63 plus the final norm and lm_head are AERO (Performance).

**Order in the index and stream**: by depth (foundation first), then in Natural Tool order m p e h s k r within each layer. That is the order
the NPU's cryptology shells take a prompt.

## 6. How a .s64 stream feeds the Ariel NPU

The NPU page describes the pass as: the user terminal (irin) → cryptology shells in tool order, each run as a Buoyancy Reflex Pendulum Node
(Foundation → Reflex → Performance) → the twelve cores (radian transistors, geometry/parenthesis, exponential, multiplication, division,
addition, subtraction, …) → the journal → the Shell 64 library return (irout). A .s64 file is that library's content, ordered to match:

* The tool order of the stream means each cryptology shell reads one contiguous run of its own states per layer. Maze norms come first, then
  Puzzle attention, Hammer experts, Stick router, Knife scales, and finally Scissors, which hands the result inward.
* The depth order means Foundation (GEO) layers stream before Reflex (MAR) and Performance (AERO). The data never skips ahead of foundation.
* The states are fixed width per tensor (16/20/23/… bits), so a core can zero an FRP root placeholder and refill it with the next state
  word at a constant stride. `d0.0` is the cleared placeholder value.
* The "radian transistor" stage is the decode: angle → magnitude code → number (§4). The multiply/add cores then run as usual. Knife
  (exponent) states feed the exponential core that sizes each MXFP4 block before Hammer states reach the multipliers.

## 7. Size and measured results (Ergo, Dec 16 2026)

| source | output / source |
|---|---|
| MXFP4 (4 bit) | 4.0× |
| E8M0 scale | 2.0× |
| BF16 | 1.25–1.44× |
| F32 (when inside the grammar) | 1.03× |

* Shard 3 (one MXFP4 expert layer, 9.71 GB, 18.0 B states): every state legal and decoded bit-exact. Output 36.19 GB (3.73×), 354 s
  convert + verify on 8 CPUs.
* Shard 2 (layer 0 dense, 1.38 GB, 0.69 B states): exact, 1.72 GB (1.25×), 39 s.
* In both runs the F32 tensors were exact only at 7 decimals. Under §1 they are now refused (see §4).
* The whole model projects to about 2.3 TB.

## 8. Verification

`convert` re-reads every packed chunk from disk and decodes it with the reference decoder (`decode_states`). It checks the tool
against the header, field = 0, kind/angle-sign consistency, |angle| ≤ 45·10^prec with prec ≤ 6, and that the angle is a multiple of step.
It also checks that the decoded bits equal the source bits for every value. `test_transmute.py` covers every dtype plus ±0, ±inf, NaN,
subnormals and chunk boundaries. It asserts the documented grammar (≤ 6 decimals) and the one-to-one property on the text of every state,
and that an out-of-range F32 tensor is refused with nothing written.

## 9. Use

```
python3 s64_transmute.py model-00003-of-00065.safetensors model-00003-of-00065.s64   # convert + verify one shard
python3 test_transmute.py                                                               # exactness tests
python3 run_bucket.py --shards 00002                                                    # one-shard upload test, no deletion
python3 run_bucket.py --storage-ok --delete-originals                                  # resumable whole-bucket job (see README)
```
