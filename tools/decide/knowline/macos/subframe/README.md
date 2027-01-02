# KnowLine-4B on the SubFrame Metal Zig core

A native SubFrame C-ABI v1 core for KnowLine-4B Gen5.5 on Apple silicon, replacing the MLX forward pass in
`../serve_mlx.py`. The authors' front end (`knowline_server.py` and `knowline_layout.py`) is unchanged and its
SHA-256 hashes are verified before every run; only the backend forward pass is the Zig + Metal core in this folder.

## Build

Requires zig 0.17.0 and Xcode's Metal toolchain (the offline `xcrun metal` compiler, `-std=metal4.1`). The
metallib is compiled offline and embedded in the core.

```sh
cd tools/decide/knowline/macos/subframe
zig build -Doptimize=ReleaseFast
# zig-out/lib/libknowline_core.dylib
```

## Run

```sh
python3 -I tools/decide/knowline/macos/subframe/serve_systemone.py \
  "$J/models/decide/knowline-4b-gen5.5" \
  --core tools/decide/knowline/macos/subframe/zig-out/lib/libknowline_core.dylib \
  --port 19140 --served-model-name knowline-4b
```

The launcher keeps the authors' `/v1/systemone` shape, read-twice behaviour and label readout, and exposes the
`knowline.systemone.v1` extension with `label_logits`.

## Measured receipts (M5 Ultra, 96 GiB, macOS 27.3.1)

- **ABI:** `subframe check-abi --core zig-out/lib/libknowline_core.dylib --model "$J/models/decide/knowline-4b-gen5.5" --json`
  passes (`status: ok`): vtable, probe_caps, create_and_load, describe_and_json, slot_lifecycle,
  prefill_decode_verify, step geometry, unknown flag rejection, commit atomicity, logits_topk. Load ~2.8 s.
- **Corpus parity vs MLX bf16 reference** (`macos/corpus.json`, 54 questions, 53 expected answers):
  - same top answer: **54/54**
  - max |Δp| per question: median **0.0001**, p90 **0.0013**, max **0.0200**
  - KL(reference || core): mean **0.00008**, max **0.00112**
  - expected answers right: **52/53** (same as MLX)
  - deterministic across passes: **True**
- **Performance** (50 corpus cases, warm pass):
  - median **71.2 ms**, p90 **77 ms**, max **545 ms** (long-twice, 4,638 tokens)
  - loaded **9.10 GiB**, peak **9.20 GiB** (`proc_pid_rusage` physical footprint)
  - MLX bf16 baseline on the same corpus: median 65.1 ms, p90 70 ms, max 481.6 ms, loaded 8.45 GiB, peak 9.74 GiB
  - meets the <137 ms/decision and <10 GiB targets; ~10–13% slower than MLX on long prompts because the GDN
    recurrence runs sequentially (`gdn_chain` ~1.36 ms/layer, ~75 ms for the 4,638-token prompt).

## Receipts

`receipts/` holds the sanitized records: `check-abi.json`, `corpus-compare.md`, `bench.md`,
`subframe-bf16.json`, `mlx-bf16-ref.json` and `parts.md`.

## Commands used for the receipts

```sh
# ABI check (under the host GPU lock)
subframe check-abi --core zig-out/lib/libknowline_core.dylib \
  --model "$J/models/decide/knowline-4b-gen5.5" --json

# corpus run (starts/stops serve_systemone.py and records answers, latency, memory)
python3 -I tools/decide/knowline/macos/subframe/bench_subframe.py /tmp/knowline-subframe.json \
  --front-end "$J/models/decide/knowline-4b-gen5.5" \
  --core tools/decide/knowline/macos/subframe/zig-out/lib/libknowline_core.dylib

# compare against the MLX bf16 reference record
python3 -I tools/decide/knowline/macos/bench.py compare REF.json /tmp/knowline-subframe.json
```

The core is a deliberate numerical change from MLX (bf16 logits through the tied head, float32 log-softmax over the
label tokens); the corpus parity above is the recorded baseline.
