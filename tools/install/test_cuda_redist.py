#!/usr/bin/env python3
"""cuda_redist.py install on local archives (file:// URLs): each archive checked against its pin, unpacked with its top
folder stripped, nvcc's targets links made, and a rerun kept; a wrong sha256 or an unsafe member is refused."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "cuda_redist.py")


def archive(path, top, files, links=()):
    with tarfile.open(path, "w:xz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size, info.mode = len(data), 0o755
            tar.addfile(info, io.BytesIO(data))
        for name, to in links:
            info = tarfile.TarInfo(f"{top}/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, to
            tar.addfile(info)
    with open(path, "rb") as f:
        return [os.path.basename(path), os.path.getsize(path), hashlib.sha256(f.read()).hexdigest()]


class CudaRedist(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.src = os.path.join(self.base, "src")
        os.makedirs(self.src)
        self.dest = os.path.join(self.base, "cuda")

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self, components):
        path = os.path.join(self.base, "manifest.json")
        with open(path, "w") as f:
            json.dump({"base": "file://" + self.src, "release": "13.3.1", "platform": "linux-sbsa",
                       "components": components}, f)
        return path

    def run_tool(self, *args):
        return subprocess.run([sys.executable, "-I", TOOL, *args], capture_output=True, text=True)

    def test_install_unpacks_links_and_keeps_a_verified_install(self):
        nvcc = archive(os.path.join(self.src, "cuda_nvcc.tar.xz"), "cuda_nvcc-linux-sbsa-13.3.73-archive",
                       {"bin/nvcc": b"#!/bin/sh\n", "include/a.h": b"a\n"}, links=[("lib/libx.so", "libx.so.13")])
        crt = archive(os.path.join(self.src, "cuda_crt.tar.xz"), "cuda_crt-linux-sbsa-13.3.73-archive",
                      {"include/crt/host_config.h": b"c\n"})
        m = self.manifest({"cuda_nvcc": nvcc, "cuda_crt": crt})
        r = self.run_tool("install", m, self.dest)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.access(os.path.join(self.dest, "bin/nvcc"), os.X_OK))
        self.assertTrue(os.path.isfile(os.path.join(self.dest, "include/crt/host_config.h")))
        self.assertEqual(os.readlink(os.path.join(self.dest, "lib/libx.so")), "libx.so.13")
        for name, to in (("include", "include"), ("lib", "lib"), ("lib64", "lib")):
            link = os.path.join(self.dest, "targets/sbsa-linux", name)
            self.assertEqual(os.path.realpath(link), os.path.realpath(os.path.join(self.dest, to)))
        r = self.run_tool("install", m, self.dest)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("installed before", r.stdout)

    def test_a_download_that_differs_from_its_pin_is_refused(self):
        nvcc = archive(os.path.join(self.src, "cuda_nvcc.tar.xz"), "top", {"bin/nvcc": b"x\n"})
        nvcc[2] = "0" * 64
        r = self.run_tool("install", self.manifest({"cuda_nvcc": nvcc}), self.dest)
        self.assertEqual(r.returncode, 1)
        self.assertIn("pinned", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.dest, "bin")))
        self.assertFalse(os.path.exists(os.path.join(self.dest, ".verified")))

    def test_an_unsafe_member_is_refused(self):
        for links in ([("lib/evil", "/etc/passwd")], [("lib/evil", "../../x")]):
            bad = archive(os.path.join(self.src, "bad.tar.xz"), "top", {"bin/nvcc": b"x\n"}, links=links)
            r = self.run_tool("install", self.manifest({"bad": bad}), self.dest)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unsafe", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(self.dest, ".verified")))

    def test_usage(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.run_tool().returncode, 2)


if __name__ == "__main__":
    unittest.main()
