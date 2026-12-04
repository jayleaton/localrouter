#!/usr/bin/env python3
"""A user-local CUDA toolkit from NVIDIA's redistributable archives, each pinned by size and sha256 (standard library
only; no sudo, no system packages). A manifest is {"base": URL, "release": "13.3.1", "platform": "linux-sbsa",
"components": {"name": ["relative/path.tar.xz", bytes, "sha256"], ...}}, the paths under base/.
  cuda_redist.py install MANIFEST DEST   download each archive (resuming DEST/.download/*.part), check its size and
                                         sha256, unpack them all into DEST (each archive's top folder stripped), link
                                         DEST/targets/<arch>-linux/{include,lib,lib64} as nvcc's profile expects, and
                                         write DEST/.verified; an install whose .verified matches the manifest is kept
  cuda_redist.py pin RELEASE PLATFORM COMPONENT...
                                         a manifest for COMPONENTs of NVIDIA's redistrib_RELEASE.json (needs the network)
Exit 1 with one line per problem."""
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request

BASE = "https://developer.download.nvidia.com/compute/cuda/redist"
TARGETS = {"linux-sbsa": "sbsa-linux", "linux-x86_64": "x86_64-linux"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def manifest_sha256(m):
    return hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()


def download(url, part, size):
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)


def unpack(archive, dest):
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            name = parts[1]
            if name.startswith("/") or ".." in name.split("/") or member.islnk():
                raise SystemExit(f"cuda_redist: {archive}: unsafe member {member.name}")
            if member.issym() and (member.linkname.startswith("/") or ".." in member.linkname.split("/")):
                raise SystemExit(f"cuda_redist: {archive}: unsafe link {member.name} -> {member.linkname}")
            member.name = name
            tar.extract(member, dest)


def install(manifest_path, dest):
    with open(manifest_path) as f:
        m = json.load(f)
    target = TARGETS.get(m.get("platform", ""))
    if not target or not m.get("components"):
        raise SystemExit(f"cuda_redist: {manifest_path} needs a platform ({', '.join(TARGETS)}) and components")
    stamp, want = os.path.join(dest, ".verified"), manifest_sha256(m)
    if os.path.isfile(stamp) and open(stamp).read().strip() == want and os.access(os.path.join(dest, "bin", "nvcc"), os.X_OK):
        print(f"cuda_redist: CUDA {m['release']} in {dest}: installed before")
        return 0
    cache = os.path.join(dest, ".download")
    os.makedirs(cache, exist_ok=True)
    problems, archives = [], []
    for name, (path, size, sha) in sorted(m["components"].items()):
        archive = os.path.join(cache, os.path.basename(path))
        if not (os.path.isfile(archive) and os.path.getsize(archive) == size and sha256_file(archive) == sha):
            print(f"cuda_redist: downloading {name} ({size} bytes)", flush=True)
            download(f"{m.get('base', BASE)}/{path}", archive + ".part", size)
            got = sha256_file(archive + ".part") if os.path.isfile(archive + ".part") else ""
            if os.path.getsize(archive + ".part") != size or got != sha:
                problems.append(f"{name}: {path} has {os.path.getsize(archive + '.part')} bytes, sha256 {got[:16]}; "
                                f"pinned {size}, {sha[:16]}")
                os.remove(archive + ".part")
                continue
            os.replace(archive + ".part", archive)
        archives.append(archive)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    for entry in os.listdir(dest):
        if entry != ".download":
            p = os.path.join(dest, entry)
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    for archive in archives:
        unpack(archive, dest)
    links = os.path.join(dest, "targets", target)
    os.makedirs(links)
    for name, to in (("include", "include"), ("lib", "lib"), ("lib64", "lib")):
        os.symlink(os.path.join("..", "..", to), os.path.join(links, name))
    with open(stamp, "w") as f:
        f.write(want + "\n")
    print(f"cuda_redist: CUDA {m['release']} ({len(archives)} components, every sha256 pinned) in {dest}")
    return 0


def pin(release, platform, names):
    with urllib.request.urlopen(f"{BASE}/redistrib_{release}.json", timeout=60) as r:
        index = json.load(r)
    components = {}
    for name in names:
        entry = (index.get(name) or {}).get(platform)
        if not isinstance(entry, dict) or "relative_path" not in entry:
            raise SystemExit(f"cuda_redist: redistrib_{release}.json has no {name} for {platform}")
        components[name] = [entry["relative_path"], int(entry["size"]), entry["sha256"]]
    print(json.dumps({"base": BASE, "release": release, "platform": platform, "components": components}, indent=1))
    return 0


def main(argv):
    if len(argv) == 3 and argv[0] == "install":
        return install(argv[1], argv[2])
    if len(argv) >= 4 and argv[0] == "pin":
        return pin(argv[1], argv[2], argv[3:])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
