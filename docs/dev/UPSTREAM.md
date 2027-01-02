# What LocalRouter carries against upstream engines

This file lists every engine-level change LocalRouter carries against the engines it runs, with each one's upstream
pull request. It counts patch files, scripted edits of upstream files, flags or workarounds that exist only because of an
upstream bug or a missing option, and vendored upstream code. Each entry gives where it lives here, what it
changes and why, whether upstream has it, and what happens next. [CONTRIBUTING.md](../../CONTRIBUTING.md#upstream-engine-changes)
requires an entry and an upstream pull request for every new one.

Audited 2026-10-31 against the latest upstream default branches:
- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) `main` at `acea3b52` (after v1.2.0);
- [plotarmordev/drama-tensorfold](https://github.com/plotarmordev/drama-tensorfold) `main` at `4d9cfb2`;
- [plotarmordev/TensorFold](https://github.com/plotarmordev/TensorFold) `drama-nvfp4` at `b1f4b9b4`;
- [huggingface/diffusers](https://github.com/huggingface/diffusers) `main` at `8edb6d8c` on 2026-11-19 (the Wan worker
  pins 0.43.0).

## Status

| # | Change | Upstream | Upstream PR | Our side |
|---|---|---|---|---|
| 1 | Drama 3 voice prefix cache, CUDA full model | ashhart/TensorFold | [#1745](https://github.com/ashhart/TensorFold/pull/1745) | drop `patches/engine/` at the first full-model pin that includes it |
| 2 | Drama 3 voice prefix cache, CUDA NVFP4 | plotarmordev/TensorFold `drama-nvfp4` | already proposed: [plotarmordev/TensorFold#4](https://github.com/plotarmordev/TensorFold/pull/4) (not ours) | drop `patches/engine-nvfp4/` once #4 merges and drama-tensorfold repins NVFP4 |
| 3 | Launchers: `--external-admission` (+ Linux `--reserve-gib`) | plotarmordev/drama-tensorfold | [#35](https://github.com/plotarmordev/drama-tensorfold/pull/35) | replace both launcher patches with flags |
| 4 | Launchers: `--parent-pid` (macOS; Linux for callers without `PR_SET_PDEATHSIG`) | plotarmordev/drama-tensorfold | [#36](https://github.com/plotarmordev/drama-tensorfold/pull/36) | as 3 |
| 5 | Launchers start under `python3 -I` | plotarmordev/drama-tensorfold | [#37](https://github.com/plotarmordev/drama-tensorfold/pull/37) | as 3 |
| 6 | Streamed `reasoning_content` keeps a trailing newline | ashhart/TensorFold | [#1743](https://github.com/ashhart/TensorFold/pull/1743) | drop the qualification exception once the chat pin includes it |
| 7 | `graph.endCapture` leaves the capture scope open on failure | ashhart/TensorFold | [#1744](https://github.com/ashhart/TensorFold/pull/1744) | drop the two `captureEnd` calls once the runtime pin includes it |
| 8 | Tokenizer has no `Lowercase` normalizer (CLIP) | ashhart/TensorFold | not opened: no upstream model needs it | keep `clip_tokenizer.zig`'s own pass |
| 9 | Chat pinned to 1.1.1 on GB10 (1.1.4 resumes only at 4,096-row chunks) | ashhart/TensorFold | none: a pin choice, no code carried | re-measure on each new release |
| 10 | cuBLASLt with a recorded algorithm; driver identity check | ashhart/TensorFold | not upstreamable: LocalRouter's attestation policy | keep |
| 11 | NVFP4 kernels copied from TensorFold v0.6.1 | ashhart/TensorFold v0.6.x | not upstreamable: unmodified copies of a frozen line | keep |
| 12 | Idol pipeline built with local, ungated encoders (no `from_pretrained` option for them) | speridlabs/idol-sdk | [#3](https://github.com/speridlabs/idol-sdk/pull/3) | drop the hand-built `IdolPipeline` once the SDK takes encoder paths |
| 13 | Wan worker: one large module on the GPU at a time under model CPU offload (forward pre-hooks) | huggingface/diffusers | none, kept local: a general exclusive offload breaks pipelines that call submodules outside the top-level hooks, and Diffusers is moving offload strategies into modular pipelines (#14304) | drop the hooks and `Engine.alone` once a pinned release offloads exclusively |
| 14 | Wan worker: the VAE's `encode` and `decode` wrapped to take the GPU alone | huggingface/diffusers | none, kept local with 13 | as 13 |
| 15 | Optional second CUDA speech lane for NVFP4 | plotarmordev/TensorFold `drama-nvfp4` | [#167](https://github.com/plotarmordev/TensorFold/pull/167) | drop 0002 when the pinned engine supports two lanes |
| 16 | Drama 3 Metal: multi-entry voice prefix cache, frame bursts, speech slot release | ashhart/TensorFold | not opened yet (needs JJ's go-ahead) | keep `patches/engine-macos/` until upstream includes it |

Not ours, and not listed above:
- The series pinned by hash in `tools/speech/drama3/pins.json` (59 patches, `engine/patches/` at drama-tensorfold
  `1a53b8ae`) and `pins-macos.json` (5 patches, `engine/nvfp4/macos/patches/` at `db6ba7da`) are drama-tensorfold's own:
  every patch's `From:` line and commit is plotarmordev's, and every pinned sha256 equals that commit's file, checked on
  2026-10-31. All 59 are in TensorFold v1.1.9, which the full model now pins with an empty series.
- The engine `tools/chat/inkling2-mini/pins.json` pins, on the Mac and the Spark: the recipe
  [jayleaton/inkling-2-mini-recipe](https://github.com/jayleaton/inkling-2-mini-recipe)
  (public) at `v1.0.0` (`b53b4f5`) builds TensorFold main `eff4e5b7` with its own `patches/metal` 0001–0002 on the Mac, and on the
  Spark Jürgen Schmied's #4441 (`jschmied/TensorFold` `dc2ca8a1`) with Mia's AI Lab's `patches/mia` 0001–0050 and its
  own `patches/mia-lane` 0001–0012, through the recipe kit release `e98657dd` it carries. LocalRouter carries none of them: it fetches the recipe by commit, the
  kit builds it on the host, and the server runs with the recipe's flags unchanged (`check_args.py`). The recipe's
  README and CREDITS.md list each patch and the upstream pull request it follows.
- `apps/mobile`'s react-native patch.

## Entries

### 1. Drama 3 voice prefix cache, CUDA full model

- **Here:** `tools/speech/drama3/patches/engine/0001-drama-a-voice-s-reference-rows-are-prefilled-once-an.patch`,
  applied by `build.sh` after upstream's series. Added in `cd45432` (#25).
- **Upstream file:** TensorFold `zig/src/native/drama_host.zig`, `zig/src/families/drama/{backbone,tower}.zig`. Our
  patch targets drama-tensorfold's old engine base (TensorFold `c7137bb3` + 59 patches); the full model now pins
  TensorFold v1.1.9 with no patches.
- **What and why:** a voice's reference rows (280–431 frames plus their transcript) were prefilled again on every
  request. The patch snapshots backbone and tower state after them and restores it for a later prompt with the same
  rows. On DGX-01, streamed first audio p50 went from 0.67–1.16 s to 0.127–0.134 s, with replies byte-identical with
  the cache on and off ([DRAMA3.md](DRAMA3.md)).
- **Upstream today:** main has the Metal counterpart (`a06a4dff`, from #1237, "CUDA stays uncached") and no CUDA
  cache.
- **General?** Yes. The upstream port cuts on a prefill chunk boundary, as Metal does, so a cached reply is the same
  bytes as an uncached one. Ours cuts at the system message, which changes chunk cuts for referenced prompts.
- **PR:** [#1745](https://github.com/ashhart/TensorFold/pull/1745). Host tests run over a fake lane (cached cuts and
  state equal uncached). The Linux CUDA host build and the macOS Metal build both compile.
- **Review:** the maintainer asked for PCM sha256 with `TF_DRAMA_REFERENCE_CACHE=0` against the default, on a
  voice → default → voice sequence with a repeat, at `TF_DRAMA_PREFILL_ROWS` 1 and 128, with 2 concurrent lanes on one
  voice, and the hit's prompt time both ways. The PR now carries `tools/zig/drama_reference_cache_check.py`, which runs
  that matrix against a CUDA build and fails on any PCM difference, a hit with the cache off, or no hit with it on.
- **Next:** run it on a GB10 and post the numbers. Not yet run: this Mac has no CUDA and the Spark wasn't reachable
  from here.

### 2. Drama 3 voice prefix cache, CUDA NVFP4

- **Here:** `tools/speech/drama3/patches/engine-nvfp4/0001-…patch`, the same cache ported to plotarmordev's `drama-nvfp4`
  branch (`b1f4b9b4`). Added in `67eb7ed` (#77).
- **Upstream today:** an equivalent pull request by another contributor,
  [plotarmordev/TensorFold#4](https://github.com/plotarmordev/TensorFold/pull/4), is open. It is chunk-aligned and
  byte-identical, with GB10 receipts.
- **PR:** none of ours. That would duplicate #4.

### 3. Launchers: external admission

- **Here:** `tools/speech/drama3/patches/pilot-external-admission.patch` (Linux `recipe/pilot.py`, `68ca3bd`, #13) and
  part of `pilot-macos-external-admission.patch` (`recipe/pilot_macos.py`, `4bf4b70`, #136). `fetch.sh` and
  `setup-macos.sh` apply them with `git apply` to a copy under `ROOT/launcher/`.
- **What and why:** the launchers enforce their own admission and abort thresholds: 88 GiB `MemAvailable` on Linux,
  and weights + 30 GiB free+inactive on macOS, each with a 34 GiB abort. On Linux the engine also has a fixed 34 GiB
  `TENSORFOLD_MEMORY_RESERVE_GIB`. LocalRouter admits each load from its own budget, so these refused loads it had
  admitted.
- **General?** Yes: a flag for any supervisor that budgets memory itself. Upstream has no equivalent (macOS's
  `--min-available-gib` cannot go below 34 GiB).
- **PR:** [drama-tensorfold#35](https://github.com/plotarmordev/drama-tensorfold/pull/35) adds `--external-admission`
  to both launchers and `--reserve-gib` to the Linux one. Tested:
  - unit tests;
  - a macOS smoke test;
  - the real NVFP4 Metal engine on this Mac Studio: at 47.7 GiB free+inactive, main refused with "Need 50.76 GiB"; the
    branch was ready in 5.6 s and served a request.

  The Linux launcher was not run end to end (no systemd/CUDA here). Our patch has run on the GB10.

### 4. Launchers: `--parent-pid`

- **Here:** part of `pilot-macos-external-admission.patch` (`4bf4b70`, #136).
- **Why:** macOS has no parent-death signal. When the worker is killed, the launcher and server stay up, holding the
  lock and the memory.
- **Linux:** our Linux worker arms `PR_SET_PDEATHSIG` on the launcher, so it has no gap here. A caller that cannot
  (a shell, another supervisor) had the same one, so #36 adds the flag to `recipe/pilot.py` too: once the parent is
  gone it stops the systemd unit and records `parent_exited`.
- **PR:** [drama-tensorfold#36](https://github.com/plotarmordev/drama-tensorfold/pull/36), both launchers. Tested on
  macOS with smoke tests using a real orphaning parent and with the real Metal engine: the supervisor exited, then
  `stop_signal` was 15, the group settled and the server was gone. On Linux, unit tests (they fail on main) mock
  systemd; not run on a Spark.

### 5. Launchers start under `python3 -I`

- **Here:** part of `pilot-macos-external-admission.patch` (`4bf4b70`, #136). Both launchers now import
  `weight_selection`, which `-I` cannot find.
- **PR:** [drama-tensorfold#37](https://github.com/plotarmordev/drama-tensorfold/pull/37). Tested: a new test fails on
  main and passes on the branch, and the real engine served a request under `-I`.

### 6. Streamed `reasoning_content` trailing newline

- **Here:** no code change. It is a named exception in the chat qualification
  (`tools/chat/qwen38-27b/qualify.py`, `STREAM_REASONING_TRAILING_WS`, `685f517`, #14), also used by `bench_macos.py`.
  The bug report draft is `tools/chat/qwen38-27b/upstream-issue-stream-reasoning-newline.md`.
- **Upstream file:** `zig/src/server/chat.zig`. The whole reply `pyStrip`s the reasoning; the stream sends it as
  decoded. The bug is still on main.
- **PR:** [#1743](https://github.com/ashhart/TensorFold/pull/1743). Tested on Metal (Qwen3.8-27B, this Mac): the stream went from 599 to 598 bytes on main's repro, equal to the whole reply; tokens and content unchanged. CI runs the zig suites.
  The maintainer approved it and rebased it onto main; it lands with their next batch.

### 7. `graph.endCapture` leaves the capture scope open

- **Here:** `src/engines/qwen_image/dit.zig` and `src/engines/minimax_h3/dit.zig` call
  `cuda.copy_source.captureEnd` themselves when `endCapture` fails (`37755e0`, #92, the 1.1.4 runtime pin).
- **Why:** since 1.1.x, `endCapture` closes copy-source's capture scope only on success. After an invalidated
  capture, every later capture and `DeviceBuffer.upload`/`fromHost` in the process is refused. This is still on main.
- **PR:** [#1744](https://github.com/ashhart/TensorFold/pull/1744). A no-GPU fake-driver test fails on main; it was compiled on Linux and CI runs it. No CUDA run.
  CUDA only: Metal has no capture scope. No review yet.

### 8. CLIP tokenizer Lowercase

- **Here:** `src/engines/kandinsky6/text/clip_tokenizer.zig` removes the `Lowercase` step from `tokenizer.json`
  before TensorFold parses it and lowercases the text itself. TensorFold's tokenizer has no `Lowercase` normalizer,
  and main still lacks one.
- **Not opened:** no TensorFold model uses a lowercasing tokenizer. Upstream's rules count code with no in-tree user as
  dead code. Revisit if TensorFold adds a CLIP or BERT-style encoder. Kandinsky-6 is GB10 only.

### 9. Chat stays on TensorFold 1.1.1 on GB10

- **Here:** `tools/chat/qwen38-27b/pins.json` (`251503f`, #97); the Mac uses 1.1.4. 1.1.4's prompt cache resumes only
  at 4,096-row prompt chunks, so a short conversation's next turn is prefilled again (first token 1.46 s, against
  0.1–0.3 s on 1.1.1; [CHAT.md](CHAT.md#why-not-114-yet)).
- **Not a patch:** we carry no code. Before the pin moves, `chat_bench.py turn` must match 1.1.1. It has not been
  measured on v1.2.0.

### 10. cuBLASLt recorded algorithm, driver identity (gaps G1, G3)

- **Here:** `src/engine/vendor/cublaslt.zig` and `src/engine/vendor/driver.zig`. They add cuBLASLt plans with a
  recorded algorithm from a pinned library, and a check of the libcuda identity. TensorFold is not changed.
- **Not upstreamable:** these implement LocalRouter's attested-library policy, not a TensorFold gap.

### 11. NVFP4 kernels from TensorFold v0.6.1

- **Here:** `kernels/cuda/nvfp4/*`, written by `tools/kernels/sync.py`. They are whole files, with only the torch
  includes and host wrappers cut.
- **Not upstreamable:** the kernels are unmodified, and the v0.6.x Python line takes no changes.

### 12. Idol pipeline with local, ungated encoders

- **Here:** `tools/asset3d/idol/worker.py` (`IdolEngine.load`, `dinov3_from_timm`). The worker builds `IdolPipeline`
  with `object.__new__` and fills in what its `__init__` would: Idol's own weights from the pinned local copy, DINOv3
  ViT-H+/16 from the ungated timm checkpoint remapped in memory into Transformers' DINOv3 graph, and the FLUX.2
  autoencoder from FLUX.2-klein-4B's `vae/` with `local_files_only`. idol-sdk is pinned at `4702a7f0`.
- **What and why:** Idol's `config.json` names its image encoders by Hub repo (`image_encoders`: the gated
  `facebook/dinov3-vith16plus-pretrain-lvd1689m` and `black-forest-labs/FLUX.2-dev`), and `ImageEncoder` loads them with
  `AutoModel.from_pretrained` / `AutoencoderKLFlux2.from_pretrained` after `require_encoder_access` checks the gate. So
  the SDK needs a Hugging Face token and accepted DINOv3 terms, and it cannot take the ungated timm layout. The shipping
  path takes no token and never fetches a gated repo. The remapped DINOv3 parameters are byte-identical to the gated
  checkpoint and its features bit-identical; the klein `vae/` gives the same latents (worker README).
- **Upstream today:** no option to pass encoder paths or modules, at the pinned commit and on `main`.
- **General?** Yes: anyone running offline or without the gated repos needs it.
- **PR:** [#3](https://github.com/speridlabs/idol-sdk/pull/3): `image_encoders` on `IdolPipeline` /
  `from_pretrained` takes each encoder from a Hub repo id, a local folder or a loaded model, and checks only repo ids
  for gated access. Checked on MPS offline with no token: the timm-remapped DINOv3 and klein's `vae/` give the avocado
  byte-identical to the stock gated pipeline (sha256 `b6e814f5…`). A loaded model is not cast: casting it to bf16 also
  cast DINOv3's fp32 RoPE `inv_freq` and changed the PLY. No review yet.
- **Next:** once #3 merges, repin idol-sdk and replace the hand-built pipeline with a `from_pretrained` call
  (`image_encoders` with the remapped DINOv3 and the local klein folder); `test_worker.py` covers the loaded graph.

### 13. Wan worker: one large module on the GPU at a time

- **Here:** `tools/video/wan/worker.py` (`Engine.load`, `Engine.alone`, `Engine.release_gpu`). After
  `enable_model_cpu_offload`, a forward pre-hook on the text encoder and on the transformer moves the other large
  modules (text encoder, transformer, VAE) to the CPU; Diffusers' hook then onloads the module. After every job the
  worker moves all three off. Diffusers is pinned at 0.43.0.
- **What and why:** `enable_model_cpu_offload` chains `accelerate.cpu_offload_with_hook(..., prev_module_hook=...)`
  along `model_cpu_offload_seq`, so onloading a module offloads only the one before it in the sequence.
  `WanImageToVideoPipeline`'s sequence is `text_encoder->image_encoder->transformer->transformer_2->vae`, but it runs
  the VAE (to encode the first frame) before the transformer. The VAE stays on the GPU through denoising, and the text
  encoder through that encode. On a 16 GB card WDDM then pages GPU memory and a step takes 85 s instead of 25 s
  ([DESKTOP.md](DESKTOP.md#measured)).
- **Upstream today:** the same chain on `main`. No issue or pull request found (searched 2026-11-19);
  [#14304](https://github.com/huggingface/diffusers/pull/14304) adds offload strategies to modular pipelines'
  `ComponentsManager` only.
- **General?** Yes: any pipeline that calls a module out of its sequence order (image to video, which encodes first)
  keeps it resident. An option such as `enable_model_cpu_offload(exclusive=True)` would offload every other hooked
  module when one onloads.
- **PR:** none; kept local. Made general, exclusive offload breaks pipelines that call a submodule outside its
  model's top-level hook. An opt-in `enable_model_cpu_offload(exclusive=True)` tried on Diffusers `main` (GB10) failed
  8 of the 226 shared memory tests: Motif image to video runs its `vision_tower` with the weights still on the CPU, and
  pipelines that override `enable_model_cpu_offload` do not take the option. Diffusers is also moving offload
  strategies into modular pipelines (#14304) rather than the classic ones. For this worker's model, Wan 2.2 TI2V-5B,
  the local hooks are verified: the same run passed the exclusive test for every Wan pipeline, and Diffusers' 20
  existing Wan offload tests.
- **Next:** when a pinned Diffusers release has such an option, replace the hooks and `Engine.alone` with it.

### 14. Wan worker: VAE `encode` and `decode` wrapped

- **Here:** `tools/video/wan/worker.py` (`Engine.load`): the VAE instance's `encode` and `decode` are replaced by
  wrappers that call `Engine.alone(vae)`, then the original method.
- **Why:** the pipelines call `vae.encode` and `vae.decode`, never `forward`, so 13's forward pre-hook never fires for
  the VAE. Diffusers' `apply_forward_hook` onloads the VAE from those methods; the wrappers move the text encoder and
  the transformer off first. Before `encode` the chain would leave the text encoder resident; before `decode` it
  already offloads the transformer, and the wrapper keeps one rule for all three modules.
- **General?** Part of 13: with that option, `apply_forward_hook` would apply it to `encode` and `decode` too.
- **PR:** none; kept local with 13, for 13's reason. The wrappers exist only to apply 13's rule to the VAE's methods,
  so they go together with 13's hooks.

### 15. Two speech lanes in the CUDA NVFP4 engine

- **Here:** `tools/speech/drama3/patches/engine-nvfp4/0002-…patch`, applied after the voice prefix cache.
  Direct clients of the built server can opt into `--parallel 2` on a single GPU. The ordinary worker still
  serves one request at a time. Each lane keeps its own reference cache and borrows the same backbone weights.
- **Upstream:** [plotarmordev/TensorFold#167](https://github.com/plotarmordev/TensorFold/pull/167) targets
  the branch used for these weights. The default branch already implements multiple lanes. The
  [disconnect check](https://github.com/plotarmordev/TensorFold/pull/168) targets that branch.
- **Removal:** drop 0002 once the pinned NVFP4 engine supports both lane counts. Verify the reference
  cache port, recompute the patched head and requalify the variant.

### 16. Drama 3 Metal: multi-entry voice prefix cache, frame bursts, speech slot release

- **Here:** `tools/speech/drama3/patches/engine-macos/0001-drama-metal-voice-prefix-cache-frame-bursts-and-slot-release.patch`,
  applied by `setup-macos.sh` after drama-tensorfold's Mac NVFP4 series (`1553cc4e`), to HEAD `6291a758…`.
- **Upstream files:** TensorFold `zig/src/native/drama_host.zig`, `zig/src/native/drama_open.zig`,
  `zig/src/core/engine_api.zig`, `zig/src/server/cli.zig`, `zig/src/server/speech.zig`, and the new
  `zig/src/native/drama_prefix_metal.zig`.
- **What and why:** the Metal host kept one recurrent-state snapshot per lane and no KV copies, so every change of
  voice re-prefilled the new voice's 280–431 reference rows (4.3–5.9 s to first audio). The patch keeps six host
  copies of the KV rows of every full-attention backbone and tower layer plus the recurrent state, keyed by the prompt
  rows through the tower's lookahead row and bounded by entries and bytes (`--prefix-cache`, `--prefix-cache-gib`);
  a hit restores them and resumes at the same chunk boundary an uncached pass uses, so cached and uncached PCM are
  byte-identical. It also generates frames in bursts (1, then 4, 8, 16) and decodes the codec in chunks of up to 16
  (warm RTF p50 0.763 to 0.606), and releases the server's `speech_inflight` slot as soon as the engine work is done
  rather than after the reply is written: the old release raced a client that sent its next request as soon as it read
  the last chunk into `503 speech output capacity is full`.
- **Upstream today:** TensorFold main has the single-snapshot Metal cache from #1237 (`a06a4dff`), not a multi-entry
  cache; the slot release race is in the same `speech.zig` on main.
- **General?** Yes: the cache is a general LRU over a prompt's invariant prefix, the slot release is a general server
  fix, and the burst sizing is host policy. The flags are explicit CLI options, not environment variables.
- **PR:** not opened yet: no public push or PR without JJ's go-ahead. The patch, host tests and Mac receipts are ready;
  the upstream PR should present the cache as an opt-in entry/byte budget, the slot release, and the burst policy.
- **Next:** open the upstream PR when JJ approves; drop `patches/engine-macos/` when upstream includes it.

