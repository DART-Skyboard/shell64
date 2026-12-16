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
No new letters, fields or per-weight extras are used. Wide F32 tensors use the kind and field letters as refinement bands (section 4). If a
tensor cannot be encoded exactly inside these limits (more than 28 bands), the converter **refuses**, writes nothing, and reports the tensor.
It never extends the grammar and never rounds.

## 2. Packed layout (the site's "Shell 64 index")

Each state is packed as `tool(3) | field(1) | kind(2) | angle(angleBits)`. The site's `app.js` uses the same formula:
`angleBits = ceil(log2(2·45·10^prec + 1))`. That gives 16 bits at 1 decimal, 20 at 2, 23 at 3, 26 at 4 and 33 at 6.

| field | bits | codes |
|---|---|---|
| tool | 3 | m=0 Maze, p=1 Puzzle, e=2 Envelope, h=3 Hammer/Rock, s=4 Stick, k=5 Knife, r=6 Scissors |
| field | 1 | 0 = single data point. 1 = field: the per-tensor field state in the header (mean of its members, as in ash-radian `fieldState`), and F32 refinement bands 2-3 (section 4) |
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

### F32: kind and field as refinement bands (exact, inside the grammar)

Six decimals give 45,000,000 angle steps per sign. That always covers MXFP4 (7 codes), E8M0 (256) and BF16 (≤ 32,767; measured prec 2–3).
A full-precision F32 tensor spanning *k* binary exponents has about *k*·2^23 codes, so most of Ergo's F32 tensors need more than one
45,000,000-step sweep. Justin's rule allows "the tool and kind can refine the angle's meaning", so F32 tensors use **bands**:

* prec = 6, step = 1. Bands are counted **top-down** from the tensor's largest code: r = top − c, band = r div 45,000,000,
  units = 45,000,000 − (r mod 45,000,000). The largest value of each band sits at 45°, so band 0 holds the tensor's biggest weights.
* Within one tool the kind and field letters name the band. The sign stays in the kind:

| band | positive | negative | meaning |
|---|---|---|---|
| 0 | `d+` | `d-` | largest magnitudes (single data point) |
| 1 | `db` | `db-` | next 45,000,000 codes ("both") |
| 2 | `fd+` | `fd-` | next, field bit set |
| 3 | `fdb` | `fdb-` | next, field bit set |

* ±0 keep `d0.0` / `db0.0`. Band 0 never gives a nonzero value the angle 0.0, so the zeros stay distinct.
* **Math path by kind (for a decoding network).** Read the tool, field and kind to get the band index b = (tool's position in `rule.tools`) × 4 + kind/field band.
  Then c = top − b·45,000,000 − (45,000,000 − units), the sign comes from d-/db-, and the F32 bit layout gives the number. BF16, E8M0 and
  MXFP4 tensors never set the field bit or use db for nonzero values, so the single-band path above applies to them unchanged.
* **Tool borrowing.** When a tensor needs more than 4 bands, its later (smaller-magnitude) bands continue in the **next tool letter in Natural Tool
  order**: m p e h s k r, wrapping r → m because Scissors hands inward to the Maze root (LEATR v2.1 §2.1, §2.3). The role tool always holds the
  largest values, and `rule.tools` lists the letters in order. At most 7 × 4 = 28 bands are possible; a wider tensor is refused with nothing written.

Measured on all **703** Ergo F32 tensors (full data, Dec 16 2026), the band counts were {1: 66, 2: 187, 3: 294, 4: 85, 5: 55, 6: 13, 7: 3}. 632 tensors fit in
their role tool. **71 borrow one extra letter**, only for their smallest-magnitude bands:

| tensors | bands | tools | why |
|---|---|---|---|
| `tok_embeddings.weight` | 7 | e → h | span 309,794,360 codes; only 17,618 of 2,147,483,648 values (0.0008 %) land in h |
| `layers.N.feed_forward.expert_output_norm.scale`, N = 1 3 6–17 19 20 22–26 28–40 42–47 49–52 54 56 57 | 5 | m → p | span > 4 × 45,000,000 codes |
| same tensor, N = 2 5 27 41 48 53 55 58–61 63 | 6 | m → p | same |
| same tensor, N = 4 62 | 7 | m → p | same |
| `layers.N.feed_forward.shared_expert_output_norm.scale`, N = 2 4 57 (5 bands), 44 (6 bands) | 5–6 | m → p | same |
| `layers.N.ffn_norm.weight`, N = 1 2 11 | 5 | m → p | same |
| `layers.N.post_ffn_residual.scale`, N = 10 19 | 5 | r → m | same |

Round trips with this rule (local, /var/tmp):

* shard 1 (embeddings, final norm, output; 4.29 B states): exact, 12.89 GB → 15.03 GB, 240 s
* shard 2 (layer 0): exact, 1.38 GB → 1.72 GB, 28 s
* shard 3 (one MXFP4 expert layer): exact, 9.71 GB → 36.19 GB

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
| MXFP4 (4 bit) | 4.0x |
| E8M0 scale | 2.0x |
| BF16 | 1.25-1.44x |
| F32 (6 decimals, banded) | 1.03x |

* Shard 1 (embeddings, final norm, output; 12.89 GB, 4.29 B states): exact, 15.03 GB (1.17x), 240 s.
* Shard 2 (layer 0 dense, 1.38 GB, 0.69 B states): exact, 1.72 GB (1.25x), 28 s.
* Shard 3 (one MXFP4 expert layer, 9.71 GB, 18.0 B states): exact, 36.19 GB (3.73x), 354 s convert + verify on 8 CPUs.
* All 703 F32 tensors fit inside the grammar with bands (section 4). The whole model projects to about 2.3 TB as an index; section 10 covers the condensed profile.

## 8. Verification

`convert` re-reads every packed chunk from disk and decodes it with the reference decoder (`decode_states`). It checks the tool
against the header (`rule.tools` for banded F32), field and kind against the band, kind/angle-sign consistency, |angle| ≤ 45·10^prec
with prec ≤ 6, and that the angle is a multiple of step.
It also checks that the decoded bits equal the source bits for every value. `test_transmute.py` covers every dtype plus ±0, ±inf, NaN,
subnormals and chunk boundaries. It asserts the documented grammar (≤ 6 decimals) and the one-to-one property on the text of every state,
that wide F32 tensors use all 8 kind/field band prefixes and borrow the next tool, and that a tensor needing more than 28 bands is refused
with nothing written. `test_condense.py` checks the condensed profile: exact dictionary + ANS round trip, merges that land only on ladder states,
the tool -> shell -> FRP group order, and that no circle constant other than Radical Circumference appears.

## 9. Use

```
python3 s64_transmute.py model-00003-of-00065.safetensors model-00003-of-00065.s64   # convert + verify one shard
python3 test_transmute.py                                                               # exactness tests
python3 test_condense.py                                                                # condensed-profile tests
python3 condense_experiment.py; python3 group_pool.py; python3 vq_experiment.py         # condensing measurements (local shards in /var/tmp/s64work)
python3 run_bucket.py --shards 00002                                                    # one-shard upload test, no deletion
python3 s64_condensed.py model-00002-of-00065.safetensors model-00002-of-00065.s64c   # exact condensed file + verify (section 12)
python3 test_condensed.py                                                               # condensed-file tests
python3 run_bucket.py --profile condensed --storage-ok --delete-originals               # resumable whole-bucket job, exact condensed (section 12)
python3 run_bucket.py --profile index --storage-ok --delete-originals                   # same job, one state per weight (.s64)
```

## 10. Condensed profile (s64_condense.py)

The index above is one state per weight. The **condensed** profile keeps the same states, but stores each distinct state **once** and
records where it recurs. This follows LEATR's own description of the cube: "it reflexes a condensed path the journal can read, store, and
build from" (radicaldeepscale.com/leatr.html).

**Grouping (in order).** States are pooled by:

1. **tool**, in Natural Tool order m p e h s k r (LEATR v2.1 §2.1);
2. **shell**, GEO → MAR → AERO by depth (§5);
3. **FRP stage** inside the layer. BRPN gives foundation = frp[], reflex = f[r], performance = fr[p] (LEATR v2.1 §3), and "foundation precedes reflex,
   which precedes performance" (§4). The stages are:
   * Foundation: tensors that first read the stream (norms, wqkv, up / up_proj, router).
   * Reflex: tensors that size or re-weight inside the branch (Knife block scales, expert output norms). Buoyancy is the cause here: the Knife
     exponent lifts or sinks each 32-value block before Hammer states reach the multipliers.
   * Performance: tensors that write the result back (wo, down / down_proj, residual blends, output).

Each (tool, shell, FRP) group carries two parts:

1. A **dictionary**: each distinct state once, packed exactly as in §2 (tool, field, kind, angle). It holds no float values.
2. An **occurrence stream**: one dictionary id per weight, in stream order (depth, then tool order), entropy-coded with ANS (rANS, `constriction`).
   The ANS model is rebuilt from per-entry counts stored next to the dictionary. ANS overhead measured 1.0000–1.0035 × the entropy.

**Lossy variants** only ever land on states that already exist on the tensor's ladder (aligned angles), so the grammar does not change:

* **merge**: within a group, near-identical points fold onto one aligned angle.
  * MXFP4 keeps 3 of its 7 nonzero ladder angles (keep7), 2 (keep5) or 1 (keep3: 0 / ±angle), chosen to minimise squared error for the group.
  * BF16 tensors become MXFP4 (E2M1 plus a Knife E8M0 scale), optionally merged.
  * F32 rounds to BF16.
* **shared patterns** ("one data point per repeated meaning"): g consecutive Hammer states inside a 32-value block become one dictionary entry,
  a pattern of g ladder states shared by the whole (tool, shell, FRP) group. The block's Knife scale is kept. K patterns cost at most
  log2 K / g bits per weight before entropy coding.

If a decoder ever needs a circumference or area, it uses Radical Circumference C = (√(d·3))² (LEATR v2.1, "Circumference").
These tools use no other circle constant.

### Measured (Ergo, shards 2 and 3, Dec 16 2026, CPU, local only)

**Exact** (bit-for-bit; size = entropy-coded ids + dictionary):

| source | measured | condensed / source |
|---|---|---|
| MXFP4 experts, layer 1 (up_proj 3.66 bits, down_proj 2.12 bits per weight) | 8.59 GB | 0.72 |
| E8M0 block scales (up 3.92, down 1.38 bits) | 0.54 GB | 0.33 |
| BF16 (attention, dense / shared FFN; 10.5–11.2 bits) | 1.95 GB | 0.66 |
| F32 norms and blends (small, so the dictionary dominates) | 0.009 GB | 3.6 (negligible in bytes) |
| both shards | 11.09 GB | **0.694** pooled per group (0.694 per tensor) |

Pooling by group changes the exact size by less than 0.1 %: it removes duplicate dictionaries but mixes distributions. So grouping is about
**order and access**, not compression. Context does not help MXFP4 either: H = 3.656 bits alone, 3.644 bits given the block's Knife scale, and
3.651 bits given the previous state.

**Lossy.** MXFP4 rows use layer-1 routed experts 0–3, run as a SiLU FFN on 64 random inputs; BF16 rows use the layer-0 dense FFN with 32 inputs.
The error columns are measured on the weights: relative Frobenius = ‖Δ‖/‖W‖, mean = mean|Δ| / mean|W|, max = max|Δ| / max|W|.
MXFP4 merge bits come from the up_proj histogram; down_proj is lower, so these figures are conservative.

| variant | bits / weight | output cosine | rel. Frobenius | mean rel | max rel |
|---|---|---|---|---|---|
| MXFP4 keep7 | 2.31 | 0.989 | 0.246 | 0.222 | 0.333 |
| MXFP4 keep5 | 2.14 | 0.985 | 0.304 | 0.294 | 0.333 |
| MXFP4 keep3 (ternary) | 1.46 | 0.947 | 0.480 | 0.451 | 0.667 |
| shared patterns g=8, K=256 | 0.95 | 0.944 | 0.504 | 0.484 | 0.750 |
| shared patterns g=4, K=16 | 0.90 | 0.922 | 0.552 | 0.534 | 0.875 |
| shared patterns g=8, K=64 | 0.71 | 0.907 | 0.610 | 0.599 | 1.125 |
| shared patterns g=16, K=1024 | 0.61 | 0.900 | 0.624 | 0.623 | 1.000 |
| shared patterns g=16, K=256 | 0.48 | 0.866 | 0.694 | 0.692 | 1.000 |
| shared patterns g=8, K=16 | 0.48 | 0.801 | 0.737 | 0.744 | 1.125 |
| BF16 → MXFP4 | 3.96 (0.25 of BF16) | 0.9986 | 0.117 | 0.108 | 0.162 |
| BF16 → MXFP4 keep5 | 2.32 | 0.988 | 0.308 | 0.297 | 0.418 |
| BF16 → MXFP4 keep3 | 1.49 | 0.970 | 0.479 | 0.477 | 0.564 |
| F32 → BF16 (embeddings) | 10.5 (0.33 of F32) | — | 1.7e-3 | 1.4e-3 | 2.0e-3 |
| F32 → BF16 (attention_norm) | 8.9 | — | 1.7e-3 | 1.4e-3 | 2.8e-3 |
| merge two whole experts into one | — | 0.694 | — | — | — |

Full per-tensor numbers are in `condense_report.json`, `vq_report*.json` and `group_report.json`. They are written by
`condense_experiment.py`, `vq_experiment.py` and `group_pool.py`. The cosines are for one layer on random inputs. Error compounds over 64 layers,
so whole-model quality is unmeasured: that needs a full forward pass, which a CPU box cannot run.

### Projection to the whole model (626.1 GB source)

Parameters: MXFP4 1.082 T (541.2 GB), E8M0 scales 33.8 GB, BF16 20.95 B (41.9 GB), F32 2.28 B (9.1 GB). Layer 1's entropy is used for all 63 MoE layers;
other layers may differ by a few percent. Scales stay exact in every profile.

| profile | experts | scales | BF16 | F32 | total |
|---|---|---|---|---|---|
| exact | 390 GB | 11.2 GB | 27.8 GB | ≈ 6–9 GB | **≈ 436 GB (0.70)** |
| keep7 + BF16→MXFP4 + F32→BF16 | 313 GB | 11.2 | 10.4 | 3.0 | ≈ 337 GB |
| keep3 + BF16→MXFP4 + F32→BF16 | 198 GB | 11.2 | 10.4 | 3.0 | ≈ 222 GB |
| patterns g=8, K=256 + BF16→MXFP4 + F32→BF16 | 129 GB | 11.2 | 10.4 | 3.0 | ≈ 153 GB |
| patterns g=16, K=1024 + BF16→MXFP4 keep3 + F32→BF16 | 82 GB | 11.2 | 3.9 | 3.0 | ≈ 100 GB (no margin) |
| patterns g=16, K=256 + BF16→MXFP4 + F32→BF16 | 65 GB | 11.2 | 10.4 | 3.0 | **≈ 89.5 GB** |

## 11. Sources

* LEATR v2.1 (Justin Craig Venable, PDF, 57 pp.):
  * §2.1 Order of Natural Tools: Maze, Puzzle, Envelope, Hammer, Stick, Knife, Scissors. Rock is optional; the Hammer serves as Rock.
  * §2.2 encode (ta²√ta)−1 and decode (ta²√ta)+1, per tool.
  * §2.3 ONTRI: Maze is the root hierarchy, with Maze↔tool pairs in both directions.
  * §2.4 the math/physics order. §2.6 the 25 LEATR orders.
  * §3 BRPN: foundation = frp[], reflex = f[r], performance = fr[p]. §4 BRPN algebra.
  * "Circumference": (√(diameter·3))².
* radicaldeepscale.com/leatr.html: BRPN = (frp √ frp); OPEN (xa²√xa)−1 assigns and CLOSE (xa²√xa)+1 releases; the condensed path.
* radicaldeepscale.com/leatr-cbs.html: the 25 orders; each tool wraps in its own (xa²√xa)±1; layers are isolated by double tagging.
* radicaldeepscale.com/ariel-npu.html (RD-ARIEL-NPU-001): the cryptology shells and the FRP stage order (§5, §6).
* leatr-ash `Training/radian/SPEC.md` and `scripts/ash/ash-radian.js`: the state grammar and the Shell 64 bridge (§1, §4).

## 12. Exact condensed file (.s64c, s64_condensed.py): the production path

This is §10's exact profile written as a real file, with a reference decoder. Every weight is still one state from §1 and §4; the F32 kind/field bands and
tool borrowing apply unchanged. Nothing is rounded, and no float values, value tables or original bytes are stored.

```
offset 0   8 bytes   magic: ASCII "S64RVC" then bytes 0x00 0x01
offset 8   8 bytes   uint64 LE: header length H
offset 16  H bytes   UTF-8 JSON header, space-padded to body_offset (4 MiB)
body                 per tensor, 64-byte aligned, at the absolute offsets in the header
```

**Layout.** Tensors are ordered by group: tool (m p e h s k r), then shell (GEO MAR AERO), then FRP stage (Foundation Reflex Performance), then
stream order. `header.groups` lists the groups in that order. Each tensor entry carries its `rule` (exactly the .s64 rule), `tool`, `shell`,
`frp`, `group`, `kind_counts`, `verified_exact` and one of two codings:

* `ans` (MXFP4, E8M0, BF16):
  * `dict`: each distinct state once, ascending, packed as in §2.
  * one uint64 count per entry.
  * `chunks`: the dictionary ids of all the tensor's weights, in tensor order, as independent rANS streams of 16,777,216 states each
    (constriction `stream.stack.AnsCoder`, 32-bit words, `encode_reverse`; model `stream.model.Categorical(counts/sum, perfect=False)`).
  * A dictionary of one entry has empty streams.
* `direct` (all F32 tensors in practice): the plain packed .s64 state stream, in chunks. This is chosen when a dictionary would not pay
  for itself (estimated ids + dictionary ≥ direct size) or would exceed 65,536 entries. F32 norms, blends and embeddings have almost every value distinct.

**Reference decoder** (`read_header`, `dictionary`, `iter_states`, `verify`): ids → dictionary state → the §4 decode (angle → magnitude code with
the rule, sign from the kind) → the source dtype's bits. `iter_states` yields exactly the states the .s64 index would hold.

**Verification before upload.** After writing, the converter re-reads the file from disk. It decodes each dictionary with the reference decoder,
requires that no entry is illegal and that every entry gives a distinct value, then ANS-decodes every chunk. Each decoder must end empty, and
every weight is compared with the source bits; direct chunks are unpacked and decoded. A tensor that fails stops the shard, and nothing is
uploaded. `test_condensed.py` checks:

* a bit-exact round trip;
* that the .s64c states equal the .s64 index states;
* the ascending, grammar-legal dictionaries (regex above, |angle| ≤ 45°);
* the group order;
* a one-entry dictionary;
* that a single flipped byte in a stream is detected.

**Measured.** The shard 2 canary (layer 0) went 1.38 GB → 0.907 GB (0.659), 13.8 s convert + verify on 7 CPUs. It was re-downloaded from the bucket
(SHA-256 matched) and verified again, independently, against the upstream OpenUncensored/Ergo-Uncensored shard: all 12 tensors bit-exact.
Full run, first shards (Dec 16 2026, every tensor verified before upload):

* shard 1 (embeddings, which are F32 and so direct-coded, plus output): 12.89 GB → 11.68 GB (0.906)
* shard 3 (layer 1 experts): 9.71 GB → 6.78 GB (0.698)
* shards 4–6: 9.71 GB → 7.96–8.00 GB (0.82)

Each MoE shard takes about 130 s convert + verify and about 35 s to upload. Layer 1 is more compressible than later layers, so the whole
model projects to about 0.8 × 626 GB ≈ 500–520 GB, not the 436 GB of §10.

**Bucket job** (`run_bucket.py --profile condensed`). For each shard it runs: download → convert + verify → budget check → upload → confirm. The budget
check requires the bucket total + this file ≤ 1 TB − 10 GB. Confirm means the remote size and Xet hash are read back. The manifest is then marked
`uploaded`, the original shard is deleted (with `--delete-originals`), and the manifest is marked `done`. Re-running the same command resumes.
Once, at the start, the job copies config, tokenizer, chat template, the source index, LICENSE.md (the Amazon Ergo Open-Weights License)
and the training-content summary into `shell64/`, with a README that explains the format and cites the license. It updates `shell64/index.json` after every shard.
