"""python tools/speech/qwen3-tts/fetch_model.py [--variant customvoice|base] [--root DIR] [--verify DIR]:
downloads the pinned MLX conversion of Qwen3-TTS (mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit or
mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16) into ROOT/<dir>/ and checks every file's sha256. Files already present
with the right digest are kept; anything else is fetched again. --verify DIR only checks that DIR holds exactly these
files with these digests (no network; exit 1 otherwise). Stdlib only. Model license: Apache-2.0."""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = os.path.join(HERE, "pins.json")
DEFAULT_ROOT = os.path.expanduser("~/.cache/localrouter-speech/models")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    part = dest + ".part"
    h = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": "localrouter-fetch-model/1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 22):
            h.update(chunk)
            f.write(chunk)
    return part, h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="customvoice", choices=("customvoice", "base"))
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--verify", metavar="DIR", help="only check DIR against the manifest")
    args = ap.parse_args()
    pins = json.load(open(PINS, encoding="utf-8"))[args.variant]
    manifest = {f["path"]: (f["size_bytes"], f["sha256"]) for f in pins["selected_files"]}
    if args.verify:
        files = {n: os.path.exists(os.path.join(args.verify, n)) and os.path.getsize(os.path.join(args.verify, n)) == size
                 and sha256_file(os.path.join(args.verify, n)) == digest for n, (size, digest) in manifest.items()}
        extra = sorted(os.path.relpath(os.path.join(d, n), args.verify) for d, _, names in os.walk(args.verify) for n in names
                       if os.path.relpath(os.path.join(d, n), args.verify) not in manifest)
        report = {"repo": pins["repo_id"], "revision": pins["revision"], "dir": args.verify, "files": files,
                  "extra": extra, "ok": all(files.values()) and not extra}
        print(json.dumps(report, indent=1))
        sys.exit(0 if report["ok"] else 1)
    out = os.path.join(args.root, pins["dir"])
    os.makedirs(out, exist_ok=True)
    report = {"repo": pins["repo_id"], "revision": pins["revision"], "license": pins["license"]["name"],
              "dir": out, "files": {}}
    ok = True
    for name, (size, digest) in manifest.items():
        dest = os.path.join(out, name)
        if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_file(dest) == digest:
            report["files"][name] = {"sha256": digest, "fetched": False, "ok": True}
            continue
        print(f"fetching {name} ({size} bytes)", file=sys.stderr, flush=True)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{pins['repo_id']}/resolve/{pins['revision']}/{name}"
        part, got = fetch(url, dest)
        good = got == digest and os.path.getsize(part) == size
        if good:
            os.replace(part, dest)
        else:
            os.remove(part)
            ok = False
        report["files"][name] = {"sha256": got, "fetched": True, "ok": good}
    extra = sorted(os.path.relpath(os.path.join(d, n), out) for d, _, names in os.walk(out) for n in names
                   if os.path.relpath(os.path.join(d, n), out) not in manifest)
    report["extra"] = extra
    report["ok"] = ok and not extra
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
