# R-GATE Provenance and Public Hygiene Receipt — Mac SubFrame Metal Zig Cores

Date: 2027-01-02. Branch: `feat/subframe-mac-integration`. Commit: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`.
Hardware: Apple M5 Ultra (96 GiB unified memory), macOS 27.3.1.

## 1. Provenance of the five SubFrame cores

| Core | Engine source / pinned revision | Patches | License / attribution | Verdict |
| --- | --- | --- | --- | --- |
| qwen3.8-27b | TensorFold native Metal qwen27 tree (pinned checkout; TensorFold 1.1.4 line) | `tools/chat/qwen38-27b/subframe/build.sh` copies the SubFrame core into the TensorFold checkout and disables two tuning env overrides; no engine fork is committed | TensorFold Apache-2.0; checkpoint `TensorFold/Qwen3.8-27B-MLX-4bit` Apache-2.0; drafter `z-lab/Qwen3.8-27B-DFlash2` Apache-2.0; root `NOTICE` credits TensorFold | **Compatible**; README credits TensorFold; weights not distributed |
| qwen4-35b-a3b | TensorFold upstream + RC13 Metal patch series (`patches/metal/0001-0033`, patched tree pinned) + `patches/subframe-core.patch` | Engine patches include mote (MIT) and oMLX (Apache-2.0) notices in `THIRD_PARTY_NOTICES.md` and `LICENSES/mote-MIT.txt` (patch 0022); oMLX attribution headers on `int8_moe_glue.metal` and `exl3_units_fused.metal` (patch 0023) | TensorFold Apache-2.0; mote MIT (Copyright (c) 2026 David Dalcu); oMLX Apache-2.0; MLX `steel/attn/nax.h` Apple MIT via oMLX; Qwen-VL tower from TensorFold; checkpoint `jayleaton/Qwen4-35B-A3B-EXL3` Apache-2.0; drafter `RadixArk/Qwen4-35B-A3B-Dflash2` declares **no licence** | **Compatible with one risk**: drafter repo has no explicit licence grant; engine-side notices present in patches/checkout, but root `NOTICE` does not list mote/oMLX or the new model licences |
| Inkling-2-Mini | TensorFold Metal engine at pinned commit `eff4e5b` plus recipe `patches/metal` series and drafter-clone patch | `tools/chat/inkling2-mini/subframe/build.sh` clones TensorFold at the pin, applies `patches/metal/*.patch`, copies the SubFrame core and builds | TensorFold Apache-2.0; checkpoint `thinkingmachines/Inkling-2-Mini` Apache-2.0; root `NOTICE` credits TensorFold | **Compatible**; README credits TensorFold; weights not distributed; root `NOTICE` does not list the Inkling weight licence |
| KnowLine-4B | Native Zig/Metal forward pass replacing MLX in `serve_mlx.py`; MLX bf16 is the parity reference | No TensorFold engine fork; front end `knowline_server.py` and `knowline_layout.py` are the authors' unmodified files, SHA-256 verified before every run | PelaAI/KnowLine-4B-Gen5.5 Apache-2.0 (weights and front end); MLX (MIT) used as reference, not vendored; root `NOTICE` does not list KnowLine or MLX | **Compatible**; root `NOTICE` does not list the KnowLine weight licence or the MLX reference |
| Muse-Glimmer-1.5-30B-NVFP4 | Standalone SubFrame Metal Zig core (built from the lane checkout; binary SHA-256 `856bac6e77361dbe579a1856af3e70ea231b5d7e7072d9b2d845abda66eaac53`, artifact commit `dfb3c47ea50f46a5e4733018971bef1f2ef8cbbe`); kernels follow TensorFold Metal kernels and the SubFrame `examples/muse-glimmer-30b-cuda` reference core | R8A recipe and frozen receipts under `tools/chat/muse-glimmer-30b/`; no TensorFold engine fork committed | SubFrame MIT/Apache-2.0; TensorFold Apache-2.0; checkpoint `meta-models/Muse-Glimmer-1.5-30B-NVFP4` Apache-2.0; assistant `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` Apache-2.0 (fetched/pinned, not wired); root `NOTICE` updated | **Compatible**; README credits TensorFold and SubFrame; weights not distributed |

### 1.1 Third-party components and licence obligations

| Component | Where used | Licence | Attribution / NOTICE obligation | Status |
| --- | --- | --- | --- | --- |
| TensorFold | Engine for qwen38, qwen4, Inkling; Qwen-VL tower; DFlash2 runtime | Apache-2.0 (pre-0.6.0 code MIT) | Preserve copyright/licence notices; root `NOTICE` credits TensorFold; engine checkouts carry their own `LICENSE`, `NOTICE`, `LICENSES/` | **Satisfied** in engine checkouts and root `NOTICE` |
| mote | qwen4 `gdn_scan.metal`, `exl3_dense_f16.metal`, `attn_tile.metal` (via patch 0022) | MIT (Copyright (c) 2026 David Dalcu) | Include copyright and permission notice in copies/substantial portions; patch 0022 adds `LICENSES/mote-MIT.txt` and `THIRD_PARTY_NOTICES.md` to the engine checkout | **Present in engine patch/checkout and root `NOTICE`** |
| oMLX | qwen4 `attn_tile.metal`, `int8_dense.metal`, `int8_moe.metal`, `int8_moe_glue.metal`, `exl3_units_fused.metal` | Apache-2.0 | Preserve notices; patch 0022 adds `THIRD_PARTY_NOTICES.md` entry; patch 0023 adds attribution headers to two kernels | **Present in engine patch/checkout and root `NOTICE`** |
| MLX `steel/attn/nax.h` | Via oMLX in qwen4 `attn_tile.metal` | Apple MIT (Copyright (c) 2025 Apple Inc.) | Notice text in patch 0022 `THIRD_PARTY_NOTICES.md`; MIT notice file in engine `LICENSES/MIT.txt` | **Present in engine patch/checkout and root `NOTICE`** |
| SubFrame | C-ABI shell and testkit | MIT/Apache-2.0 | Root `LICENSE` Apache-2.0; qwen4 README credits SubFrame | **Satisfied** |
| MLX (mlx_lm) | KnowLine parity reference | MIT | No MLX code copied into the KnowLine core; reference only | **No copying obligation**; root `NOTICE` credits MLX steel attention |
| PelaAI KnowLine front end | `knowline_server.py`, `knowline_layout.py` from the weights directory | Apache-2.0 | Unmodified, SHA-256 verified; weights not distributed | **Satisfied** |
| Model weights | qwen38 checkpoint/drafter, qwen4 checkpoint/drafter, Inkling, KnowLine, Muse-Glimmer checkpoint/assistant | qwen38 Apache-2.0; qwen4 checkpoint Apache-2.0; qwen4 drafter **no licence declared**; Inkling Apache-2.0; KnowLine Apache-2.0; Muse-Glimmer checkpoint/assistant Apache-2.0 | Weights are downloaded by fetch scripts, not distributed; root `NOTICE` now lists the new model licences | **Gap closed** for the model licences; qwen4 drafter has no licence grant (flagged for JJ) |

### 1.2 Provenance verdict

**Compatible, with one licence risk:**

1. **Root `NOTICE` updated.** It now credits TensorFold, SubFrame, mote (MIT), oMLX (Apache-2.0), MLX steel attention (Apple MIT), PelaAI KnowLine (Apache-2.0), and the new model weight licences (qwen3.8-27b checkpoint/drafter, qwen4 checkpoint/drafter, Inkling-2-Mini, KnowLine-4B, Muse-Glimmer checkpoint/assistant), and states that LocalRouter does not redistribute model weights.
2. **qwen4 drafter licence risk.** `RadixArk/Qwen4-35B-A3B-Dflash2` declares no licence. No explicit grant means default all-rights-reserved; the repo does not redistribute the weights, but the fetch script downloads them. Users should verify permission before use/redistribution. This is recorded in `tools/chat/qwen4-35b/recipe/README.md`, `tools/chat/qwen4-35b/pins-macos.json`, and root `NOTICE` (flagged for JJ).
3. **Engine-side notices are present.** qwen4 patch 0022 adds `LICENSES/mote-MIT.txt` and `THIRD_PARTY_NOTICES.md` entries for mote, oMLX, and MLX steel attention; patch 0023 adds oMLX attribution headers to `int8_moe_glue.metal` and `exl3_units_fused.metal`. TensorFold's own `NOTICE`, `LICENSE`, and `LICENSES/` are preserved in the pinned checkouts. No GPL/AGPL or other copyleft obligation was found in the ported paths.
4. **No code was copied from the model weights or from MLX into the KnowLine core.** The KnowLine front end is the authors' unmodified Apache-2.0 code, SHA-256 verified; the MLX reference is used only for parity receipts.

## 2. Public hygiene audit

Command run from the integration checkout:

```sh
PYTHONPATH=<subframe-testkit>/src python3 -m recipe_testkit publish-check \
  --history --revs origin/main..HEAD .
```

**Exit code: 1 — FAIL.** Result: **889 finding(s) across 2283 files** (683 tree + 206 history). **Branch-introduced tree findings: 0.** The remaining findings are pre-existing origin/main content plus old-blob history findings from earlier branch commits.

### 2.1 Branch-introduced vs pre-existing

| Class | Count | Notes |
| --- | ---: | --- |
| Branch-introduced tree findings | **0** | After cleanup of the lines added by `origin/main..HEAD` |
| Pre-existing origin/main tree findings | 683 | Docs/tests/changelogs already present on `origin/main` |
| Branch-introduced history findings | 32 | Old-blob/line-classified history findings from earlier branch commits (24 home directories, 6 private IPv4 10/8, 2 email-like matches); not rewritten to preserve frozen SHAs |
| Pre-existing origin/main history findings | 174 | Pre-existing docs/changelog content, including new blobs of modified docs/NOTICE |
| AI attribution trailers | 0 | None in commits or files |
| Commit identities not public | 0 | All commits in `origin/main..HEAD` are Jay Leaton with the public GitHub noreply identity |

Tree findings by rule (all pre-existing origin/main): machine host names 326; home directories 166; Tailscale/private IPv6 88; private IPv4 192.168/16 32; e-mail addresses 23; CGNAT/Tailscale IPv4 15; credential assignments 8 (dummy/test tokens and env placeholders, not live secrets); private IPv4 10/8 22; private IPv4 172.16/12 3. History findings: machine host names 99; home directories 94; Tailscale/private IPv6 2; private IPv4 192.168/16 2; e-mail addresses 3; private IPv4 10/8 6.

### 2.2 Branch-introduced hygiene fixes

- **Private IP test fixture:** `src/engines/subframe.zig` used a private 10/8 rendezvous address; replaced with the TEST-NET-3 documentation range `203.0.113.10`.
- **Home-directory examples:** scrubbed branch-introduced tilde-home and absolute user-home examples in `docs/dev/CHAT.md`, `tools/chat/qwen4-35b/README.md`, `tools/chat/muse-glimmer-30b/README.md`, `tools/chat/muse-glimmer-30b/receipts/README.md`, and `tools/decide/knowline/macos/config.example.json` (replaced with `$MODELS` / `/path/to/...`).
- **Drama3 synthetic committer email:** changed the drama3 synthetic committer email from the invalid-example form to `build-engine@example.com` in `tools/speech/drama3/setup-macos.sh` and `tools/speech/drama3/pins-macos.json`; recomputed and updated `patched_head` (`1553cc4eb4a11c2499c372c490530c8711b8b52c`) and `engine_patches.head` (`6291a7587e335525b39e3687074cca8a3ec2a8a0`), and updated the matching docs/receipt references.
- **Unpublishable `.log` receipts:** removed the 15 tracked `.log` files introduced by `origin/main..HEAD` plus the R8A `serve-final.log` (16 total). Converted needed summaries into `.md`/`.json`: `tools/chat/inkling2-mini/subframe/receipts/probes.md`, `tools/chat/qwen38-27b/subframe/receipts/smoke.json`, `tools/chat/qwen38-27b/subframe/receipts/multislot-smoke.json`, `tools/chat/muse-glimmer-30b/receipts/serve-final.md`, `tools/decide/knowline/macos/subframe/receipts/bench.md`, `corpus-compare.md`, `parts.md`; README references updated.
- **Root `NOTICE`:** added SubFrame, mote (MIT), oMLX (Apache-2.0), MLX steel attention (Apple MIT), PelaAI KnowLine (Apache-2.0), and the new model weight licences (qwen3.8-27b, qwen4, Inkling, KnowLine, Muse-Glimmer), explicitly noting LocalRouter does not redistribute model weights and flagging the qwen4 drafter's no-licence status for JJ.

### 2.3 Remaining non-zero items

- **Pre-existing origin/main tree findings (683):** repo-wide docs/tests/changelogs not authored by the integration; fixing them requires a separate repository-wide hygiene pass.
- **History findings (206 total: 32 branch-classified + 174 pre-existing):** the branch-classified history findings are from old blobs in earlier branch commits (before the cleanup) and the R8A commits; eliminating them would require rewriting history and changing the frozen R8A HEAD `52051257` and the audited commit SHAs. Not rewritten; reported as remaining non-zero items.
- **No live secrets found.** The 8 credential-assignment findings are dummy/test tokens or env placeholders.
- **No AI trailers.** Commit messages and files contain no AI attribution trailers; commit identities are public.

### 2.4 Hygiene verdict

**FAIL** on the full-tree `publish-check --history` gate: exit code 1 with 889 findings (683 pre-existing tree, 174 pre-existing history, 32 branch-classified old-blob history). **Branch-introduced tree findings: 0.** No live secrets, no AI trailers, and no non-public commit identities were found. The R7 integration receipt's zero-findings hygiene claim is corrected.
