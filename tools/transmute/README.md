# tools/transmute: Shell 64 Transmutation

Converts open-weight safetensors models into the Shell 64 Reflex Variable State index (`.s64`). Each weight is replaced by one Tool Radian
state, `<tool>[f]<kind><angle>`, packed as `tool(3)|field(1)|kind(2)|angle`. No raw weight values are stored. See [SPEC.md](SPEC.md).

- `s64_transmute.py`: converter + reference decoder (verification only). `python3 s64_transmute.py in.safetensors out.s64`
- `test_transmute.py`: exactness and grammar tests (every dtype, ±0, inf/NaN, chunk edges, refusal outside the grammar)
- `run_bucket.py`: resumable Hugging Face bucket job (download → convert → verify → upload → confirm → optional delete), manifest + log

Requires Python 3.10+, numpy, huggingface_hub, hf_xet. Uses `HF_TOKEN` from the environment.
