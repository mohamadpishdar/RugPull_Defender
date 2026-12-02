#!/usr/bin/env python3
"""
Record everything needed to reproduce a rerun: library versions, GPU, the
Hugging Face commit of CodeBERT, and SHA-256 checksums of every input file and
script. The first call writes <out>/manifest.json. Later calls (for example
after a Colab disconnect) reuse the stored CodeBERT commit, so all seeds are
trained on the same weights, and report any library version that changed.

Usage:
    python record_environment.py --root /content/rpd --out <drive>/rpd_rerun --plan "nocommstr:42,1,2,3,4;..."
Prints the CodeBERT commit on the last line.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def versions():
    out = {"python": platform.python_version()}
    for mod in ("torch", "transformers", "tokenizers", "numpy", "pandas", "scipy", "sklearn", "huggingface_hub"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="")
    args = ap.parse_args()
    path = os.path.join(args.out, "manifest.json")
    old = json.load(open(path)) if os.path.exists(path) else None

    if old and old.get("codebert_revision"):
        rev = old["codebert_revision"]
    else:
        from huggingface_hub import model_info
        rev = model_info("microsoft/codebert-base").sha

    files = {}
    for sub in ("data", "variants", "scripts", "crpwarner", "forta_rules", "codebert_released"):
        d = os.path.join(args.root, sub)
        for dirpath, _, names in os.walk(d):
            for n in sorted(names):
                if n.endswith((".pyc",)):
                    continue
                p = os.path.join(dirpath, n)
                files[os.path.relpath(p, args.root)] = sha256(p)

    now = {"recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "versions": versions(), "plan": args.plan}
    if old is None:
        manifest = {"codebert_revision": rev, "files": files, "sessions": [now]}
    else:
        manifest = old
        changed = {k: (manifest["files"].get(k), v) for k, v in files.items() if manifest["files"].get(k) != v}
        if changed:
            print("WARNING: input files differ from the first session:", sorted(changed))
        first = manifest["sessions"][0]["versions"]
        diff = {k: (first.get(k), v) for k, v in now["versions"].items() if first.get(k) != v}
        if diff:
            print("NOTE: library versions or GPU differ from the first session:", diff)
        manifest["sessions"].append(now)
    os.makedirs(args.out, exist_ok=True)
    json.dump(manifest, open(path, "w"), indent=1)
    print("versions:", now["versions"])
    print("manifest:", path)
    print(rev)


if __name__ == "__main__":
    sys.exit(main())
