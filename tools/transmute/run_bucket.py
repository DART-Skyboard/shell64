#!/usr/bin/env python3
"""Resumable whole-bucket Shell 64 transmutation job.

For each safetensors shard: download -> convert + verify (exact) -> upload shell64/<stem>.s64 -> confirm size + Xet hash
by re-reading the bucket -> (only with --delete-originals) delete the original shard -> manifest entry with SHA-256.
Shards already 'done' in the manifest are skipped, so re-running the same command resumes.
"""
import argparse, datetime, json, os, sys, threading, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s64_transmute as T
from huggingface_hub import HfApi
import hf_xet

def now(): return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

class Job:
    def __init__(self, a):
        self.a = a; self.api = HfApi(token=os.environ["HF_TOKEN"])
        os.makedirs(a.work, exist_ok=True)
        self.manifest = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {"bucket": a.bucket, "shards": {}}
    def log(self, msg):
        line = f"[{now()}] {msg}"; print(line, flush=True)
        with open(self.a.log, "a") as f: f.write(line + "\n")
    def save(self):
        tmp = self.a.manifest + ".tmp"; json.dump(self.manifest, open(tmp, "w"), indent=1); os.replace(tmp, self.a.manifest)
    def info(self, path):
        for f in self.api.get_bucket_paths_info(self.a.bucket, [path]): return f
        return None
    def download(self, name):
        dst = os.path.join(self.a.work, name); remote = self.info(name)
        if remote is None: raise RuntimeError(f"{name} missing from bucket")
        if not (os.path.exists(dst) and os.path.getsize(dst) == remote.size):
            self.api.download_bucket_files(self.a.bucket, [(remote, dst)], raise_on_missing_files=True)
        if os.path.getsize(dst) != remote.size: raise RuntimeError(f"{name}: size mismatch after download")
        return dst, remote

    def shard_list(self):
        idx = os.path.join(self.a.work, "model.safetensors.index.json")
        self.api.download_bucket_files(self.a.bucket, [("model.safetensors.index.json", idx)], raise_on_missing_files=True)
        wm = json.load(open(idx))["weight_map"]
        return sorted(set(wm.values())), wm

    def run(self):
        a = self.a; shards, wm = self.shard_list()
        if a.shards: shards = [s for s in shards if any(x in s for x in a.shards)]
        todo = [s for s in shards if self.manifest["shards"].get(s, {}).get("status") != "done"]
        self.log(f"start: {len(shards)} shards selected, {len(todo)} to do, delete_originals={a.delete_originals}")
        if a.projected_total and not a.storage_ok:
            self.log(f"STOP: projected output {a.projected_total/1e12:.2f} TB needs confirmed storage (pass --storage-ok after checking the plan)."); return 2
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
            out = os.path.join(a.work, s.replace(".safetensors", ".s64"))
            try:
                hdr, st = T.convert(src, out, workers=a.workers)
            except T.PrecisionLimit as e:
                self.log(f"STOP: {s} cannot be encoded exactly inside the documented grammar; nothing uploaded or deleted. " + str(e).replace(chr(10), " | "))
                return 5
            t2 = time.time()
            if not st["all_exact"] or st["illegal_states"]:
                self.log(f"STOP: {s} not exact: {st}"); return 3
            sha = T.sha256(out); xh = hf_xet.hash_files([out])[0].hash
            dest = f"{a.prefix}/{os.path.basename(out)}"
            self.api.batch_bucket_files(a.bucket, add=[(out, dest)])
            t3 = time.time()
            r = self.info(dest)
            if r is None or r.size != os.path.getsize(out) or r.xet_hash != xh:
                self.log(f"STOP: upload of {dest} not confirmed (remote={r})"); return 4
            entry = {"status": "done", "source": s, "source_size": remote.size, "source_xet": remote.xet_hash, "output": dest,
                     "output_size": r.size, "sha256": sha, "xet_hash": xh, "states": st["states"], "tensors": sorted(hdr["tensors"]),
                     "extended_precision_tensors": st["extended_precision_tensors"], "exact": True,
                     "secs": {"download": round(t1 - t0, 1), "convert_verify": round(t2 - t1, 1), "upload": round(t3 - t2, 1)}, "at": now()}
            if a.delete_originals:
                self.api.batch_bucket_files(a.bucket, delete=[s])
                entry["original_deleted"] = self.info(s) is None
            self.manifest["shards"][s] = entry; self.save()
            os.remove(out); os.remove(src)
            self.log(f"done {s}: {st['states']} states exact, {remote.size/1e9:.2f} GB -> {r.size/1e9:.2f} GB, "
                     f"dl {entry['secs']['download']}s conv+verify {entry['secs']['convert_verify']}s up {entry['secs']['upload']}s, "
                     f"original_deleted={entry.get('original_deleted', False)}")
            self.publish_index(wm)
        self.log("all selected shards done"); return 0

    def publish_index(self, wm):
        done = {k: v for k, v in self.manifest["shards"].items() if v.get("status") == "done"}
        tens = {t: v["output"] for v in done.values() for t in v["tensors"]}
        idx = {"format": "shell64-rvs", "version": T.VERSION, "spec": "https://github.com/DART-Skyboard/shell64/blob/main/tools/transmute/SPEC.md",
               "derived_from": "Amazon-FMR/Ergo via OpenUncensored/Ergo-Uncensored, under the Amazon Ergo Open-Weights License (LICENSE.md)",
               "complete": len(done) == len(set(wm.values())), "tensor_files": tens, "manifest": done}
        self.api.batch_bucket_files(self.a.bucket, add=[(json.dumps(idx, indent=1).encode(), f"{self.a.prefix}/index.json")])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", default="dartspacepunk/Shell-64-Ergo-Uncensored-bucket")
    p.add_argument("--work", default="/var/tmp/s64work")
    p.add_argument("--prefix", default="shell64")
    p.add_argument("--log", default="/workspace/shell64-research/run.log")
    p.add_argument("--manifest", default="/workspace/shell64-research/manifest.json")
    p.add_argument("--shards", nargs="*", help="substring filter, e.g. 00002")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--delete-originals", action="store_true")
    p.add_argument("--storage-ok", action="store_true", help="confirm the account can hold the projected output")
    p.add_argument("--projected-total", type=float, default=2.3e12)
    a = p.parse_args()
    if a.shards: a.projected_total = 0      # small explicit test runs skip the full-run storage gate
    j = Job(a)
    try: sys.exit(j.run())
    except Exception:
        j.log("ERROR " + traceback.format_exc().replace("\n", " | ")); sys.exit(1)

if __name__ == "__main__":
    main()
