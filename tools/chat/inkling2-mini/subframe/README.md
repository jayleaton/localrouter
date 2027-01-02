# Inkling-2-Mini on the SubFrame Metal Zig core

A SubFrame C-ABI v1 core for Inkling-2-Mini on Apple silicon. It wraps TensorFold's Metal engine at the recipe's
pinned commit (`eff4e5b`) plus the recipe's `patches/metal` series and a small drafter-clone patch, so the model's
NVFP4/MXFP8 weights, DFlash2 drafter, vision tower and KV cache stay the TensorFold implementation while the
SubFrame shell serves them through `subframe serve`.

## Build

Requires zig 0.17.0 and Xcode's Metal toolchain. `build.sh` clones TensorFold at the pinned commit, applies
`patches/metal/*.patch`, copies `src/core.zig` and `build_subframe.zig` into the engine, and builds
`zig-out/lib/libinkling2_core.dylib`.

```sh
# fresh checkout under ROOT/tensorfold
tools/chat/inkling2-mini/subframe/build.sh ROOT

# or reuse the recipe's already-pinned TensorFold engine
tools/chat/inkling2-mini/subframe/build.sh ROOT --engine "$INKLING_ROOT/engine"
```

## Run

```sh
subframe serve --core "$INKLING_CORE" \
  --model "$INKLING_MODEL" \
  --drafter "$INKLING_DRAFTER_DIR" --spec-mode draft \
  --host 127.0.0.1 --port 19141 --model-name inkling-2-mini \
  --max-batch-size 8 --max-context-tokens 131072 \
  --prefill-chunk-cold 256 --prefill-chunk-mixed 16 \
  --tokenizer "$INKLING_MODEL" --deterministic
```

`make_launch.py` writes the Mac SubFrame launch JSON used by `check_args.py`; the profile's `subframe` step runs
it after building the core.

## Measured receipts (M5 Ultra, 96 GiB, macOS 27.3.1)

- **ABI:** `subframe check-abi --core zig-out/lib/libinkling2_core.dylib --model "$INKLING_MODEL" --json` passes
  (`status: ok`): vtable, probe_caps, create_and_load, describe_and_json, slot_lifecycle, prefill_decode_verify,
  slot_cow, step_buffer_and_geometry, unknown_step_flag_rejection, batch_commit_preflight_atomicity, logits_topk.
- **KL eval (self-reference, 128 tokens, top-k 64):** decode / verify16 / prefill all `mean_kl 0.0`,
  `peak_kl 0.0`, `top1_match_rate 1.0`, `missing_support_count 0`.
- **Cold boot (start to healthy):** SubFrame candidate **4.01 s** vs TensorFold baseline **6.82 s**.
- **In-process microbenchmarks:** decode **37.00 tok/s** (27.02 ms/token, 64-token prompt; batch-2 **39.93 tok/s**);
  prefill **799 / 737 / 657 tok/s** at 512 / 2,048 / 8,192 tokens (chunk 256); speculative verify width 7
  **32.26 tok/s** with 2.31 accepted tokens per step (111.60 verify tokens/s; batch-2 **64.82 tok/s**, 224.23 verify
  tokens/s).
- **Prefix cache gate:** `cache_parity`, `image_prefix_cache` and `cold_warm` pass; warm decode **61.65 tok/s**
  with 3,656 cached tokens and 10.1x TTFT speedup.
- **Interleaved multi-chat probe:** two 16,384-token sessions plus a short request: short TTFT **1.68 s** and decode
  **23.07 tok/s** with `--prefill-chunk-cold 256 --prefill-chunk-mixed 16` (long sessions 15.8 / 15.0 tok/s).
- **BetterBench** (quick 5-pass decode; concurrency/prefill config in `receipts/betterbench/`):
  - decode single-stream (40 runs): candidate median **52.69 tok/s** vs baseline **56.65 tok/s** (candidate ~7% slower);
    candidate TTFT median **417.8 ms** vs baseline **215.7 ms**.
  - concurrency (8 requests/level): candidate **46.8 / 60.9 / 74.0 / 91.3 tok/s** at levels 1/2/4/8 vs baseline
    **56.4 / 75.7 / 76.0 / 77.1**; candidate beats baseline at level 8 (91.3 vs 77.1), close at level 4, lower at 1/2.
  - prefill (2 runs/depth): candidate **657.1 / 652.5 / 604.3 tok/s** at 2,000 / 8,000 / 16,000 tokens vs baseline
    **709.8 / 668.0 / 613.1** (candidate ~1–7% slower).
  - cold boot: candidate **4.01 s** vs baseline **6.82 s** (candidate faster).
- **Full gate:** `subframe gate` **PASS** — 6 passed, 0 failed, 7 skipped (partial coverage: hashes/nondeterminism need
  `--hashes`, long_context/mmlu/grounded/tools/kl_eval need their inputs) in 424.09 s: cache_parity, canary,
  readiness (3/3), image_prefix_cache, cold_warm, coding_acceptance (4/4).

## SubFrame CLI patch

The stock SubFrame CLI's output codec does not parse Inkling's native
`<|message_model|>name<|content_invoke_tool_json|>{...}<|end_message|>` tool-call markup. The recipe carries
`patches/subframe/0001-inkling2-output-codec.patch` (adds an Inkling output codec to `rk-server/src/codec.rs`);
apply it to the SubFrame checkout and rebuild `rk-cli` before running the tool-calling gates:

```sh
git -C "$SUBFRAME" apply tools/chat/inkling2-mini/subframe/patches/subframe/0001-inkling2-output-codec.patch
(cd "$SUBFRAME" && cargo build --release -p rk-cli)
```

## Receipts

`receipts/` holds the sanitized records: `check-abi.json`, `kl-{decode,verify16,prefill}.json`,
`cold-boot.json`, `gate-prefix.json`, `bench-{decode,prefill,verify}.json`, `probes.md`,
and `betterbench/` (baseline and candidate decode/concurrency/prefill JSON).

## Commands used for the receipts

```sh
# ABI check (under the host GPU lock)
subframe check-abi --core zig-out/lib/libinkling2_core.dylib --model "$INKLING_MODEL" --json

# KL eval (self-reference)
subframe kl-eval --core zig-out/lib/libinkling2_core.dylib --ref-core zig-out/lib/libinkling2_core.dylib \
  --model "$INKLING_MODEL" --mode decode --tokens 128 --top-k 64 --out kl-decode.json
subframe kl-eval --core zig-out/lib/libinkling2_core.dylib --ref-core zig-out/lib/libinkling2_core.dylib \
  --model "$INKLING_MODEL" --mode verify16 --tokens 128 --top-k 64 --out kl-verify16.json
subframe kl-eval --core zig-out/lib/libinkling2_core.dylib --ref-core zig-out/lib/libinkling2_core.dylib \
  --model "$INKLING_MODEL" --mode prefill --tokens 128 --top-k 64 --out kl-prefill.json

# gate against a running server
subframe gate --url http://127.0.0.1:19141 --model inkling-2-mini --output gate.json

# BetterBench phases against baseline and candidate
betterbench run --no-update-check --endpoint http://127.0.0.1:PORT/v1 --model inkling-2-mini \
  --out PHASE.json --no-html --decode --passes 10
betterbench run --no-update-check --endpoint http://127.0.0.1:PORT/v1 --model inkling-2-mini \
  --out PHASE.json --no-html --concurrency
betterbench run --no-update-check --endpoint http://127.0.0.1:PORT/v1 --model inkling-2-mini \
  --out PHASE.json --no-html --prefill --passes 10
```

The core is a deliberate numerical change from the TensorFold baseline server's own shell; the recorded receipts
above are the baseline for review.
