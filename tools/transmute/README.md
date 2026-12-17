# tools/transmute: Shell 64 Transmutation

Converts open-weight safetensors models into the Shell 64 Reflex Variable State index (`.s64`). Each weight is replaced by one Tool Radian
state, `<tool>[f]<kind><angle>`, packed as `tool(3)|field(1)|kind(2)|angle`. No raw weight values are stored. See [SPEC.md](SPEC.md).

- `s64_transmute.py`: converter + reference decoder (verification only). `python3 s64_transmute.py in.safetensors out.s64`
- `test_transmute.py`: exactness and grammar tests (every dtype, ±0, inf/NaN, chunk edges, F32 kind/field bands and tool borrowing, refusal beyond 28 bands)
- `s64_condense.py`: condensed profile (dictionary of distinct states + ANS occurrence stream per tool/shell/FRP group; merge and shared-pattern lossy variants)
- `test_condense.py`: condensed-profile tests
- `condense_experiment.py`, `group_pool.py`, `vq_experiment.py`: local measurements on real shards; results in `*_report*.json` (SPEC section 10)
- `s64_condensed.py`: exact condensed file (.s64c) converter + reference decoder (SPEC section 12)
- `test_condensed.py`: .s64c round-trip, state-identity and corruption tests
- `run_bucket.py`: resumable Hugging Face bucket job, --profile condensed|index (download → convert → verify → upload → confirm → optional delete), manifest + log

Requires Python 3.10+, numpy, huggingface_hub, hf_xet (constriction for the condensed profile). Uses `HF_TOKEN` from the environment.
