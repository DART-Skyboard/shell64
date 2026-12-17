#!/usr/bin/env python3
"""Resumable whole-bucket Shell 64 transmutation job.

Profiles: --profile index (one packed state per weight, .s64) or --profile condensed (exact condensed profile, .s64c).
For each safetensors shard: download -> convert + verify bit-exact (every tensor, decoded from the written file)
-> budget check (bucket total stays under --budget) -> upload <prefix>/<stem>.<ext> -> confirm remote size + Xet hash
-> manifest 'uploaded' -> (only with --delete-originals) delete the original shard -> manifest 'done'.
Shards already 'done' are skipped and 'uploaded' ones only finish their deletion, so re-running the same command resumes.
"""
import argparse, datetime, json, os, sys, threading, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T
import s64_condensed as K
from huggingface_hub import HfApi
import hf_xet

EXTRAS = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
          "chat_template.jinja", "LICENSE.md", "Amazon_Ergo_Public_Summary_of_Training_Content.pdf", "model.safetensors.index.json"]
GB = 1e9

def now(): return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

README = """# Amazon Ergo (uncensored copy) as a Shell 64 Reflex Variable State index: exact condensed profile

This folder holds **Amazon Ergo** (ErgoForCausalLM, 64 layers, 256 routed experts, 1.1 T parameters), taken from the copy at
OpenUncensored/Ergo-Uncensored, re-encoded into the **Shell 64 Reflex Variable State (RVS)** index used by LEATR
(DART Meadow | Radical Deepscale). The encoding is **exact**: every weight of every shard decodes back to its original bits,
and the converter verified this for every tensor before uploading.

## License

The model is licensed under the **Amazon Ergo Open-Weights License**, included here as [LICENSE.md](LICENSE.md) (its condition 1
requires that the license is included with all copies or substantial portions of the Model). Use of these files is subject to
that license and its Acceptable Use Policy (Exhibit A). This is a modified (re-encoded) copy; it is not provided, endorsed or
supported by Amazon. The training-content summary is included as Amazon_Ergo_Public_Summary_of_Training_Content.pdf.

## Files

* model-NNNNN-of-00065.s64c: one per original safetensors shard (same tensors, same names)
* config.json, generation_config.json, tokenizer.*, chat_template.jinja: unchanged from the source
* model.safetensors.index.json: the source's tensor -> shard map (shard names end in .safetensors; the .s64c file has the same stem)
* index.json: tensor -> .s64c file, plus the manifest (SHA-256 and Xet hash per file, source shard hash, verification result)

## Format (.s64c, version 1)

    offset 0   8 bytes  magic "S64RVC" 0x00 0x01
    offset 8   8 bytes  uint64 LE header length H
    offset 16  H bytes  UTF-8 JSON header, space-padded to body_offset (4 MiB)
    body       per tensor, 64-byte aligned, at the absolute offsets given in the header

Every weight is one Tool Radian state <tool>[f]<kind><angle> (tools m p e h s k r; kinds d- d+ db d; |angle| <= 45 degrees;
1 to 6 decimals), packed as tool(3) | field(1) | kind(2) | angle. Tensors are laid out by group: tool, then shell
(GEO MAR AERO), then FRP stage (Foundation Reflex Performance). Each tensor uses one of two codings:

* ans: a dictionary of its distinct states (each state once, ascending), a uint64 count per entry, then the dictionary ids
  of all its weights in order, rANS-coded with the constriction library (stream.stack.AnsCoder, 32-bit words,
  model stream.model.Categorical(counts/sum, perfect=False)), one independent stream per 16,777,216 states.
* direct: the plain packed state stream (used for F32 tensors, whose values are almost all distinct).

To decode a weight: state -> (tool, field, kind, angle) -> magnitude code with the tensor's rule (base, top, step, prec, bands,
tools) -> sign from the kind -> the source dtype's bit layout (MXFP4 E2M1 nibble scaled by its block's E8M0 Knife state, BF16, F32).
The full specification and the reference decoder (s64_condensed.py: read_header, iter_states, verify) are at
https://github.com/DART-Skyboard/shell64/tree/main/tools/transmute (SPEC.md sections 2, 4 and 10).
"""

class Job:
    def __init__(self, a):
        self.a = a; self.api = HfApi(token=os.environ["HF_TOKEN"])
        os.makedirs(a.work, exist_ok=True)
        self.ext = ".s64c" if a.profile == "condensed" else ".s64"
        self.manifest = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {"bucket": a.bucket, "profile": a.profile, "shards": {}}
    def log(self, msg):
        line = f"[{now()}] {msg}"; print(line, flush=True)
        with open(self.a.log, "a") as f: f.write(line + "\n")
    def save(self):
        tmp = self.a.manifest + ".tmp"; json.dump(self.manifest, open(tmp, "w"), indent=1); os.replace(tmp, self.a.manifest)
    def info(self, path):
        for f in self.api.get_bucket_paths_info(self.a.bucket, [path]): return f
        return None
    def bucket_size(self): return self.api.bucket_info(self.a.bucket).size
    def download(self, name):
        dst = os.path.join(self.a.work, name); remote = self.info(name)
        if remote is None: raise RuntimeError(f"{name} missing from bucket")
        if not (os.path.exists(dst) and os.path.getsize(dst) == remote.size):
            self.api.download_bucket_files(self.a.bucket, [(remote, dst)], raise_on_missing_files=True)
        if os.path.getsize(dst) != remote.size: raise RuntimeError(f"{name}: size mismatch after download")
        return dst, remote
    def upload_confirm(self, local, dest):
        xh = hf_xet.hash_files([local])[0].hash
        self.api.batch_bucket_files(self.a.bucket, add=[(local, dest)])
        r = self.info(dest)
        ok = r is not None and r.size == os.path.getsize(local) and r.xet_hash == xh
        return ok, xh, r

    def shard_list(self):
        idx = os.path.join(self.a.work, "model.safetensors.index.json")
        if not os.path.exists(idx):
            self.api.download_bucket_files(self.a.bucket, [("model.safetensors.index.json", idx)], raise_on_missing_files=True)
        wm = json.load(open(idx))["weight_map"]
        return sorted(set(wm.values())), wm

    def extras(self):
        if self.manifest.get("extras_done"): return
        out = {}
        for name in EXTRAS:
            local = os.path.join(self.a.work, "extra-" + name)
            r = self.info(name)
            if r is None: raise RuntimeError(f"{name} missing from bucket")
            if not (os.path.exists(local) and os.path.getsize(local) == r.size):
                self.api.download_bucket_files(self.a.bucket, [(r, local)], raise_on_missing_files=True)
            ok, xh, rr = self.upload_confirm(local, f"{self.a.prefix}/{name}")
            if not ok: raise RuntimeError(f"extra {name} upload not confirmed")
            out[name] = {"size": rr.size, "xet_hash": xh}
        rd = os.path.join(self.a.work, "extra-README.md"); open(rd, "w").write(README)
        ok, xh, rr = self.upload_confirm(rd, f"{self.a.prefix}/README.md")
        if not ok: raise RuntimeError("README upload not confirmed")
        out["README.md"] = {"size": rr.size, "xet_hash": xh}
        self.manifest["extras"] = out; self.manifest["extras_done"] = True; self.save()
        self.log(f"extras uploaded to {self.a.prefix}/: {', '.join(out)}")

    def finish_delete(self, s, entry):
        if self.a.delete_originals and not entry.get("original_deleted"):
            if self.info(s) is not None: self.api.batch_bucket_files(self.a.bucket, delete=[s])
            entry["original_deleted"] = self.info(s) is None
            if not entry["original_deleted"]: raise RuntimeError(f"{s}: original still present after delete")
        entry["status"] = "done" if (entry.get("original_deleted") or not self.a.delete_originals) else "uploaded"
        self.save()

    def run(self):
        a = self.a; shards, wm = self.shard_list()
        if a.shards: shards = [s for s in shards if any(x in s for x in a.shards)]
        for s in shards:                      # finish interrupted shards (uploaded + confirmed, original not yet deleted)
            e = self.manifest["shards"].get(s)
            if e and e.get("status") == "uploaded": self.finish_delete(s, e); self.log(f"resumed {s}: status {e['status']}")
        todo = [s for s in shards if self.manifest["shards"].get(s, {}).get("status") not in ("done", "uploaded")]
        size0 = self.bucket_size()
        self.log(f"start: profile={a.profile} {len(shards)} shards selected, {len(todo)} to do, delete_originals={a.delete_originals}, "
                 f"bucket {size0/GB:.1f} GB, budget {a.budget/GB:.0f} GB")
        if not a.storage_ok:
            self.log("STOP: pass --storage-ok after confirming the plan's storage (public bucket budget)."); return 2
        if a.profile == "condensed": self.extras()
        pre = {}
        def prefetch(name):
            try: pre[name] = self.download(name)
            except Exception as e: pre[name] = e
        th = None
        for i, s in enumerate(todo):
            t0 = time.time()
            if th: th.join()
            got = pre.pop(s, None) or self.download(s)
            if isinstance(got, Exception): raise got
            src, remote = got
            nxt = todo[i + 1] if i + 1 < len(todo) else None
            th = threading.Thread(target=prefetch, args=(nxt,)) if nxt else None
            if th: th.start()
            t1 = time.time()
            out = os.path.join(a.work, s.replace(".safetensors", self.ext))
            try:
                if a.profile == "condensed":
                    hdr, st = K.convert(src, out, workers=a.workers, log=lambda m: None)
                    exact = st["all_exact"]
                else:
                    hdr, st = T.convert(src, out, workers=a.workers)
                    exact = st["all_exact"] and not st["illegal_states"]
            except T.PrecisionLimit as e:
                self.log(f"STOP: {s} cannot be encoded exactly inside the documented grammar; nothing uploaded or deleted. " + str(e).replace(chr(10), " | "))
                return 5
            t2 = time.time()
            if not exact:
                self.log(f"STOP: {s} not exact: {st.get('not_exact', st)}; nothing uploaded or deleted"); return 3
            osz = os.path.getsize(out); cur = self.bucket_size()
            if cur + osz > a.budget - a.margin:
                self.log(f"STOP: uploading {osz/GB:.2f} GB would take the bucket from {cur/GB:.1f} GB past budget {a.budget/GB:.0f} GB "
                         f"(margin {a.margin/GB:.0f} GB); nothing uploaded"); return 6
            sha = T.sha256(out); dest = f"{a.prefix}/{os.path.basename(out)}"
            ok, xh, r = self.upload_confirm(out, dest)
            t3 = time.time()
            if not ok:
                self.log(f"STOP: upload of {dest} not confirmed (remote={r}); original kept"); return 4
            entry = {"status": "uploaded", "source": s, "source_size": remote.size, "source_xet": remote.xet_hash, "output": dest,
                     "output_size": r.size, "sha256": sha, "xet_hash": xh, "states": st["states"], "tensors": sorted(hdr["tensors"]),
                     "exact": True, "profile": a.profile, "codings": st.get("codings"),
                     "tool_borrowing_tensors": st.get("tool_borrowing_tensors", {}),
                     "secs": {"download": round(t1 - t0, 1), "convert_verify": round(t2 - t1, 1), "upload": round(t3 - t2, 1)}, "at": now()}
            self.manifest["shards"][s] = entry; self.save()
            self.finish_delete(s, entry)
            os.remove(out); os.remove(src)
            self.log(f"done {s}: {st['states']} states exact, {remote.size/GB:.2f} GB -> {r.size/GB:.2f} GB ({r.size/remote.size:.3f}), "
                     f"dl-wait {entry['secs']['download']}s conv+verify {entry['secs']['convert_verify']}s up {entry['secs']['upload']}s, "
                     f"original_deleted={entry.get('original_deleted', False)}, bucket {self.bucket_size()/GB:.1f} GB")
            self.publish_index(wm)
        self.log("all selected shards done"); return 0

    def publish_index(self, wm):
        done = {k: v for k, v in self.manifest["shards"].items() if v.get("status") in ("done", "uploaded")}
        tens = {t: v["output"] for v in done.values() for t in v["tensors"]}
        fmt = "shell64-rvs-condensed" if self.a.profile == "condensed" else "shell64-rvs"
        idx = {"format": fmt, "version": K.VERSION if self.a.profile == "condensed" else T.VERSION, "profile": self.a.profile,
               "spec": "https://github.com/DART-Skyboard/shell64/tree/main/tools/transmute (SPEC.md)",
               "license": "Amazon Ergo Open-Weights License (LICENSE.md, included in this folder)",
               "derived_from": "Amazon Ergo via OpenUncensored/Ergo-Uncensored, re-encoded exactly (every tensor verified bit-exact)",
               "complete": len(done) == len(set(wm.values())), "shards_done": len(done), "shards_total": len(set(wm.values())),
               "extras": self.manifest.get("extras", {}), "tensor_files": tens, "manifest": done}
        self.api.batch_bucket_files(self.a.bucket, add=[(json.dumps(idx, indent=1).encode(), f"{self.a.prefix}/index.json")])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["index", "condensed"], default="condensed")
    p.add_argument("--bucket", default="dartspacepunk/Shell-64-Ergo-Uncensored-bucket")
    p.add_argument("--work", default="/var/tmp/s64work")
    p.add_argument("--prefix", default="shell64")
    p.add_argument("--log", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--shards", nargs="*", help="substring filter, e.g. 00002")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--delete-originals", action="store_true")
    p.add_argument("--storage-ok", action="store_true", help="confirm the account can hold the output (1 TB public)")
    p.add_argument("--budget", type=float, default=1e12, help="hard cap on the bucket total, bytes")
    p.add_argument("--margin", type=float, default=10e9)
    a = p.parse_args()
    a.log = a.log or f"/workspace/shell64-research/run-{a.profile}.log"
    a.manifest = a.manifest or f"/workspace/shell64-research/manifest-{a.profile}.json"
    j = Job(a)
    try: sys.exit(j.run())
    except Exception:
        j.log("ERROR " + traceback.format_exc().replace("\n", " | ")); sys.exit(1)

if __name__ == "__main__":
    main()
