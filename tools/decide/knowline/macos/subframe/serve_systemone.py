"""LocalRouter's launcher for KnowLine-4B's /v1/systemone server on the native SubFrame Metal Zig core.

It keeps the authors' unchanged front end (knowline_server.py + knowline_layout.py, hashes verified) and replaces
only the backend forward pass with the SubFrame core library (libknowline_core.dylib): one prefill per question,
the last position's bf16 logits through the tied head, then float32 log-softmax over the label tokens.

    serve_systemone.py FRONT_END_DIR --port N [--core LIB] [--served-model-name ID] [--max-seq-len N]
"""

import argparse
import ctypes
import hashlib
import json
import os
import signal
import sys
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_char_p, c_float, c_int32, c_uint32, c_uint64, c_void_p

HERE = os.path.dirname(os.path.abspath(__file__))
REVIEWED = {
    "knowline_server.py": "1b4c73419ce597cbf5635a8171b2fe981b577a9cf4856fb9387ce261e81a3729",
    "knowline_layout.py": "aa0fb35619f4883edd6c3bd1cc6dc259f41f082cfe0471e586c60d783da2af9d",
}
SF_ABI_VERSION = (1 << 16) | 0
SF_STEP_PREFILL = 0
SF_STEP_FLAG_DETERMINISTIC = 1
SF_STEP_FLAG_RETURN_TOPK = 4


def verify(front_end):
    for name, want in REVIEWED.items():
        try:
            with open(os.path.join(front_end, name), "rb") as f:
                got = hashlib.sha256(f.read()).hexdigest()
        except OSError as e:
            sys.exit(f"{name} is missing from {front_end}: {e.strerror}")
        if got != want:
            sys.exit(f"{name} in {front_end} is not the reviewed file (sha256 {got}); refusing to run it")


class SfCoreCreateParams(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32), ("device_index", c_uint32),
                ("max_batch_slots", c_uint32), ("max_seq_len", c_uint32), ("flags", c_uint32),
                ("topology", c_void_p), ("core_options_json", c_char_p)]


class SfWeightLoadParams(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32), ("flags", c_uint32), ("_pad0", c_uint32),
                ("model_dir", c_char_p), ("aux_dir", c_char_p), ("spill_dir", c_char_p)]


class SfStepInput(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32), ("mode", c_uint32), ("flags", c_uint32),
                ("num_slots", c_uint32), ("total_tokens", c_uint32), ("top_k", c_uint32), ("_pad0", c_uint32),
                ("slot_ids", POINTER(c_uint32)), ("pos_offsets", POINTER(c_uint32)),
                ("row_counts", POINTER(c_uint32)), ("token_ids", POINTER(c_uint32)),
                ("vision_span_counts", c_void_p), ("vision_spans", c_void_p)]


class SfStepOutput(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32), ("out_tokens_cap", c_uint32),
                ("out_topk_rows_cap", c_uint32), ("out_tokens", POINTER(c_uint32)),
                ("out_accepted_counts", POINTER(c_uint32)), ("out_top_ids", POINTER(c_uint32)),
                ("out_top_logits", POINTER(c_float)), ("out_row_lse", POINTER(c_float))]


class SfStepTelemetry(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32), ("graphs_replayed", c_uint32),
                ("total_launches", c_uint32), ("kv_pages_used", c_uint32), ("phases_cap", c_uint32),
                ("phases_written", c_uint32), ("_pad0", c_uint32), ("core_host_ns", c_uint64),
                ("gpu_step_ns", c_uint64), ("phases", c_void_p)]


class SfCoreVtableV1(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32)] + [(f"fn{i}", c_void_p) for i in range(28)]


class SfExtensionHeader(Structure):
    _fields_ = [("struct_size", c_uint32), ("abi_version", c_uint32)]


class SystemoneExt(Structure):
    _fields_ = [("header", SfExtensionHeader), ("label_logits", c_void_p)]


class SubFrameBackend:
    def __init__(self, core_path, weights_dir, tok, max_seq_len=8192):
        self.tok = tok
        self.max_seq_len = max_seq_len
        import threading
        self.lock = threading.Lock()
        lib = ctypes.CDLL(core_path)
        lib.sf_core_export_v1.restype = POINTER(SfCoreVtableV1)
        vt = lib.sf_core_export_v1().contents
        if vt.struct_size < 232 or (vt.abi_version >> 16) != 1:
            raise RuntimeError(f"core vtable is not ABI v1 (size={vt.struct_size}, version={vt.abi_version:#x})")
        self.core_create = CFUNCTYPE(c_int32, POINTER(SfCoreCreateParams), POINTER(c_void_p))(vt.fn1)
        self.core_load_weights = CFUNCTYPE(c_int32, c_void_p, POINTER(SfWeightLoadParams))(vt.fn2)
        self.core_destroy = CFUNCTYPE(None, c_void_p)(vt.fn5)
        self.core_last_error = CFUNCTYPE(c_char_p, c_void_p)(vt.fn6)
        self.slot_alloc = CFUNCTYPE(c_int32, c_void_p, POINTER(c_uint32))(vt.fn7)
        self.slot_free = CFUNCTYPE(c_int32, c_void_p, c_uint32)(vt.fn8)
        self.slot_reset = CFUNCTYPE(c_int32, c_void_p, c_uint32)(vt.fn9)
        self.step = CFUNCTYPE(c_int32, c_void_p, POINTER(SfStepInput), POINTER(SfStepOutput), POINTER(SfStepTelemetry))(vt.fn17)
        lib.sf_core_query_extension_v1.argtypes = [c_char_p]
        lib.sf_core_query_extension_v1.restype = c_void_p
        ext_ptr = lib.sf_core_query_extension_v1(b"knowline.systemone.v1")
        if not ext_ptr:
            raise RuntimeError("core does not export knowline.systemone.v1")
        ext = ctypes.cast(ext_ptr, POINTER(SystemoneExt)).contents
        self.label_logits = CFUNCTYPE(c_int32, c_void_p, c_uint32, POINTER(c_uint32), c_uint32, POINTER(c_float))(ext.label_logits)
        warm_ptr = lib.sf_core_query_extension_v1(b"subframe.warmup.v1")
        self.core_warmup = None
        if warm_ptr:
            class WarmupExt(Structure):
                _fields_ = [("header", SfExtensionHeader), ("core_warmup", c_void_p)]
            wext = ctypes.cast(warm_ptr, POINTER(WarmupExt)).contents
            self.core_warmup = CFUNCTYPE(c_int32, c_void_p, c_void_p, c_void_p)(wext.core_warmup)

        params = SfCoreCreateParams(struct_size=ctypes.sizeof(SfCoreCreateParams), abi_version=SF_ABI_VERSION,
                                    device_index=0, max_batch_slots=1, max_seq_len=max_seq_len, flags=0,
                                    topology=None, core_options_json=None)
        core = c_void_p()
        rc = self.core_create(byref(params), byref(core))
        if rc != 0:
            raise RuntimeError(f"core_create failed ({rc}): {self.core_last_error(None).decode()}")
        self.core = core
        wl = SfWeightLoadParams(struct_size=ctypes.sizeof(SfWeightLoadParams), abi_version=SF_ABI_VERSION,
                                flags=0, _pad0=0, model_dir=weights_dir.encode(), aux_dir=None, spill_dir=None)
        rc = self.core_load_weights(self.core, byref(wl))
        if rc != 0:
            raise RuntimeError(f"core_load_weights failed ({rc}): {self.core_last_error(self.core).decode()}")
        if self.core_warmup is not None:
            rc = self.core_warmup(self.core, None, None)
            if rc != 0:
                raise RuntimeError(f"core_warmup failed ({rc}): {self.core_last_error(self.core).decode()}")
        slot = c_uint32()
        rc = self.slot_alloc(self.core, byref(slot))
        if rc != 0:
            raise RuntimeError(f"slot_alloc failed ({rc}): {self.core_last_error(self.core).decode()}")
        self.slot = slot.value
        self.resident = 0

    def warm(self, prefix, media):
        if media:
            raise ValueError("text only: pictures are not served on macOS")

    def score(self, text, media, ids):
        if media:
            raise ValueError("text only: pictures are not served on macOS")
        tokens = self.tok.encode(text, add_special_tokens=False)
        n = len(tokens)
        if n == 0:
            raise ValueError("empty prompt")
        if n > self.max_seq_len:
            raise ValueError(f"prompt is {n} tokens, over the {self.max_seq_len}-token limit")
        with self.lock:
            rc = self.slot_reset(self.core, self.slot)
            if rc != 0:
                raise RuntimeError(f"slot_reset failed ({rc}): {self.core_last_error(self.core).decode()}")
            slot_ids = (c_uint32 * 1)(self.slot)
            pos = (c_uint32 * 1)(0)
            rows = (c_uint32 * 1)(n)
            tok_arr = (c_uint32 * n)(*tokens)
            out_tokens = (c_uint32 * 1)()
            out_top_ids = (c_uint32 * 1)()
            out_top_logits = (c_float * 1)()
            out_row_lse = (c_float * 1)()
            si = SfStepInput(struct_size=ctypes.sizeof(SfStepInput), abi_version=SF_ABI_VERSION,
                             mode=SF_STEP_PREFILL, flags=SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK,
                             num_slots=1, total_tokens=n, top_k=1, _pad0=0,
                             slot_ids=slot_ids, pos_offsets=pos, row_counts=rows, token_ids=tok_arr,
                             vision_span_counts=None, vision_spans=None)
            so = SfStepOutput(struct_size=ctypes.sizeof(SfStepOutput), abi_version=SF_ABI_VERSION,
                              out_tokens_cap=1, out_topk_rows_cap=1, out_tokens=out_tokens,
                              out_accepted_counts=None, out_top_ids=out_top_ids,
                              out_top_logits=out_top_logits, out_row_lse=out_row_lse)
            rc = self.step(self.core, byref(si), byref(so), None)
            if rc != 0:
                raise RuntimeError(f"step failed ({rc}): {self.core_last_error(self.core).decode()}")
            lse = float(out_row_lse[0])
            label_ids = (c_uint32 * len(ids))(*ids)
            out_logits = (c_float * len(ids))()
            rc = self.label_logits(self.core, self.slot, label_ids, len(ids), out_logits)
            if rc != 0:
                raise RuntimeError(f"label_logits failed ({rc}): {self.core_last_error(self.core).decode()}")
            return [float(out_logits[i]) - lse for i in range(len(ids))], n

    def close(self):
        if getattr(self, "core", None):
            self.slot_free(self.core, self.slot)
            self.core_destroy(self.core)
            self.core = None


def bind(self):
    import socketserver
    socketserver.TCPServer.server_bind(self)
    self.server_name, self.server_port = self.server_address[:2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("front_end", help="PelaAI/KnowLine-4B-Gen5.5 at the pinned revision: front end, tokenizer, weights")
    p.add_argument("--core", default=os.path.join(HERE, "zig-out", "lib", "libknowline_core.dylib"))
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--served-model-name", default="knowline-4b")
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--temperatures", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--read-twice", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--twice-max-tokens", type=int, default=3000)
    p.add_argument("--header", action="store_true")
    p.add_argument("--header-min-questions", type=int, default=1)
    a = p.parse_args()
    front_end = os.path.abspath(a.front_end)
    core_path = os.path.abspath(a.core)
    verify(front_end)
    if not os.path.exists(core_path):
        sys.exit(f"core library {core_path} not found (run zig build in the subframe recipe)")
    sys.dont_write_bytecode = True
    sys.path.insert(0, front_end)
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    import knowline_server as ks
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(front_end)
    backend = SubFrameBackend(core_path, front_end, tok, max_seq_len=a.max_seq_len)
    ks.HF = lambda *_args, **_kwargs: backend
    ks.Server.server_bind = bind
    print(f"knowline-subframe: core {core_path} loaded from {front_end}", file=sys.stderr, flush=True)
    argv = ["knowline_server.py", "--model", front_end, "--backend", "hf", "--host", "127.0.0.1",
            "--port", str(a.port), "--served-model-name", a.served_model_name, "--workers", str(a.workers),
            "--temperature", str(a.temperature), "--twice-max-tokens", str(a.twice_max_tokens),
            "--header-min-questions", str(a.header_min_questions)]
    argv.append("--read-twice" if a.read_twice else "--no-read-twice")
    if a.header:
        argv.append("--header")
    if a.temperatures:
        argv += ["--temperatures", a.temperatures]
    sys.argv = argv
    try:
        ks.main()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
