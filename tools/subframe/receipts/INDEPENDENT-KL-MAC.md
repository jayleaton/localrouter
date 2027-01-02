# R-GATE Independent KL Parity Receipt — Mac SubFrame Metal Zig Cores

Date: 2027-01-02. Branch: `feat/subframe-mac-integration`. Commit: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`.
Hardware: Apple M5 Ultra (96 GiB unified memory), macOS 27.3.1. All live Metal runs serialized with the host GPU lock.

## Method

- Estimator: top-64 truncated KL(P_ref || P_cand) with tail correction, matching SubFrame `kl-eval`'s `row_top_and_kld`:
  - `P_ref` from the reference top-64 ids/logits and row LSE; `P_cand` from the candidate top-64 ids/logits and row LSE.
  - Missing candidate support falls back to `cand_min_log_prob - 2.0`; tail mass `1 - sum(P_ref)` is added with the candidate tail `max(1 - sum(P_cand), 1e-12)`.
  - Non-finite or negative KL is rejected; values below `1e-12` are reported as `0.0`.
- Top-1 parity: paired greedy top-1 id equality per scored row.
- Every regime below reports actually scored tokens, raw match counts, missing-support counts, finite check, digests, commit SHA, flags, and replay commands.
- **Self-consistency `kl-eval --core X --ref-core X` is banned** and is not accepted as independent evidence. The Inkling `kl-{decode,verify16,prefill}.json` receipts in the repo are self-reference only and are explicitly excluded.
- Gate: `mean KL < 0.01` and `top-1 >= 96%` on every regime. Regimes without an independent reference run are reported as **unverified / FAIL**, not passed.

## 1. qwen3.8-27b

Independent reference: native TensorFold qwen27 engine (instrumented only to dump top-64 logits; engine math unchanged).

| Regime | Scored tokens | Top-k | Mean KL | p95 KL | p99 KL | Peak KL | Top-1 matches | Top-1 rate | Missing support (count / rows) | Finite | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| decode | 256 | 64 | 0.0009215777045596493 | 0.002187608929730866 | 0.004104371857314689 | 0.005618875402240042 | 250 / 256 | 97.65625% | 187 / 155 | true | PASS |
| prefill | 256 | 64 | 3.435678095409535e-14 | 0.0 | 0.0 | 7.229213220577858e-12 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| verify16 | 256 | 64 | 0.0013155074750819075 | 0.0030901661861020167 | 0.004045366446670895 | 0.007462989938491375 | 248 / 256 | 96.875% | 242 / 177 | true | PASS |
| concurrent c=1 | 256 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=2 | 512 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 512 / 512 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=3 | 768 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 768 / 768 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=4 | 1024 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 1024 / 1024 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=5 | 1280 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 1280 / 1280 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=6 | 1536 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 1536 / 1536 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=7 | 1792 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 1792 / 1792 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=8 | 2048 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 2048 / 2048 | 100.0% | 0 / 0 | true | PASS |

Digests and flags:

- Candidate core dylib SHA-256: `6edc8b83e1f7b8f538f70e5ca7e48501881bd0cf5a22cfcec8ad9354f2da23b6`
- Candidate source `tools/chat/qwen38-27b/subframe/src/core.zig` SHA-256: `5ce527958724c4f1c9041468b4912ce68c84afe6f989fc10d7edd655f6bf2939`
- Reference binary SHA-256 (single-stream instrumented logit dump): `c72e4d81063f65f81a7aaa478a9f5422ccb7973c7d1fadad1556a8b766aa9a49`
- Reference binary SHA-256 (batch harness, same engine plus `--batch N`): `ce632d04cb1debe2721cecc184c522322fc6e330331a1d56afab929661166a40`
- Reference binary original SHA-256 (before logit dump): `d094cf374dcbc025f578f16facf89fdf7306e7bf4dca7f411b9417d89476c2d0`
- Commit SHA: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`
- Summary receipts: `tools/subframe/receipts/qwen38-kl-summary.json` (decode/prefill/verify16), `tools/subframe/receipts/qwen38-concurrent-kl-summary.json` (concurrent c=1..8)
- Flags: candidate server `--spec-mode mtp --allow-teacher-force`, `--prefill-chunk-cold 2048 --prefill-chunk-mixed 512`, `--max-batch-size 8 --max-context-tokens 57344`; reference `--no-warmup --topk 64` with `--chunk 128` (decode), `--chunk 64` (prefill), `--chunk 16` (verify16). Candidate tokens: canonical 288-token sequence; decode `eval_start=32` (256 scored), prefill 256 tokens, verify16 256 tokens. Reference decode used `--teacher --reference decode256.json`.
- **Concurrent c=1..8:** native `tf-qwen27-run --run --model ... --tokens prompt32.json --max-tokens 256 --chunk 32 --topk 64 --batch N --no-warmup` (batched `Round` of N slots, one row per slot per step, 256 steps) vs candidate core ABI `SF_STEP_DECODE` with `num_slots=N`, `row_counts=[1]*N`, `RETURN_TOPK`, `top_k=64`, loaded with `aux_dir=none` (plain decode). All N=1..8 matched exactly: 0.0 mean KL, 100% top-1, zero missing support.
- Regimes not covered by an independent KL run: vision (not wired in the SubFrame core), MTP tree beyond verify16. Marked **unverified / FAIL** for the per-regime gate; the precision audit covers them separately.

Replay (placeholders are the candidate core, model, drafter, native reference binary, port, output dir):

```sh
# candidate teacher-force trace (decode/prefill/verify16)
subframe serve --core "$QWEN38_CORE" --model "$QWEN38_MODEL" --drafter "$QWEN38_DRAFTER" \
  --spec-mode mtp --host 127.0.0.1 --port "$PORT" --model-name qwen3.8-27b \
  --max-batch-size 8 --max-context-tokens 57344 \
  --prefill-chunk-cold 2048 --prefill-chunk-mixed 512 --allow-teacher-force
# POST /v1/internal/teacher_force with {"token_ids": ..., "mode": "decode|prefill|verify16", "top_k": 64, ...}
# native reference
tf-qwen27-run --run --model "$QWEN38_MODEL" --tokens prompt32.json --max-tokens 256 \
  --reference decode256.json --teacher --no-warmup --topk 64 --chunk 128
tf-qwen27-run --run --model "$QWEN38_MODEL" --tokens prefill256.json --max-tokens 1 \
  --prefill-eval --no-warmup --topk 64 --chunk 64
tf-qwen27-run --run --model "$QWEN38_MODEL" --tokens verify256.json --max-tokens 1 \
  --verify-eval --no-warmup --topk 64 --chunk 16
# compute top-64 truncated KL with tail correction and fallback cand_min_log_prob - 2.0
```

## 2. qwen4-35b-a3b

Independent reference: native TensorFold RC13 qwen4 engine (instrumented only to dump top-64 logits; engine math unchanged).

| Regime | Scored tokens | Top-k | Mean KL | p95 KL | p99 KL | Peak KL | Top-1 matches | Top-1 rate | Missing support (count / rows) | Finite | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| decode | 256 | 64 | 0.004891024189536671 | 0.01682070405094407 | 0.032433999484541426 | 0.24590512771614692 | 252 / 256 | 98.4375% | 855 / 249 | true | PASS |
| prefill | 256 | 64 | 2.219244000598646e-09 | 0.0 | 3.7070347668066044e-11 | 2.852970416757021e-07 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| verify16 | 256 | 64 | 1.5234674969536923e-09 | 0.0 | 4.172700314234365e-12 | 3.2040758531696166e-07 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=1 | 256 | 64 | 9.247651334698114e-08 | 6.958436387420075e-08 | 4.979262897317644e-07 | 1.295418291751689e-05 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=2 | 512 | 64 | 9.247651334698114e-08 | 6.958436387420075e-08 | 1.0559147646566984e-06 | 1.295418291751689e-05 | 512 / 512 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=3 | 768 | 64 | 8.892394321406095e-08 | 3.6456876136264566e-08 | 1.0559147646566984e-06 | 1.295418291751689e-05 | 768 / 768 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=4 | 1024 | 64 | 1.5462414889062407e-07 | 6.507742388819152e-08 | 1.0559147646566984e-06 | 2.2698270417547873e-05 | 1024 / 1024 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=5 | 1280 | 64 | 5.978409222991376e-08 | 1.9309505859954895e-08 | 2.63661862418457e-07 | 1.295418291751689e-05 | 1280 / 1280 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=6 | 1536 | 64 | 6.550584832195677e-08 | 3.7323097985619056e-08 | 4.8166766592203e-07 | 1.295418291751689e-05 | 1536 / 1536 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=7 | 1792 | 64 | 6.750952259581649e-08 | 7.192121095284618e-08 | 4.8166766592203e-07 | 1.295418291751689e-05 | 1792 / 1792 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=8 | 2048 | 64 | 6.500480883653829e-08 | 4.4182027390606554e-08 | 5.549626650755166e-07 | 1.295418291751689e-05 | 2048 / 2048 | 100.0% | 0 / 0 | true | PASS |

Digests and flags:

- Candidate core dylib SHA-256: `7b0cd86b3d212e06f99f99d684c3f093cbe7ea680bc24937577900f2da02bb55`
- Candidate source `tools/chat/qwen4-35b/recipe/src/qwen4_subframe_core.zig` SHA-256: `37daa6ef044019781be45785b8c94d208608a9cdb90e8690d531d891b72076fc`
- Reference binary SHA-256 (instrumented native server with meta dump): `f0b380282be8409ab441373173e5defb9d72fa635228f5a08b3f109c1d3eca86`
- Reference binary SHA-256 (native chain-verify probe, `qwen4-verify-probe`): `0d7cf9a348a10070514c452219f886976edae2881f1eff6ad61a5f9ffa976e42`
- Reference binary original SHA-256 (before logit dump): `05f317841871c9a436d23d1bf6f007adf2d5a2c3c43cd10d14aed3471dfcc25b`
- Commit SHA: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`
- Summary receipts: `tools/subframe/receipts/qwen4-kl-summary.json` (decode/prefill), `tools/subframe/receipts/qwen4-verify16-kl-summary.json`, `tools/subframe/receipts/qwen4-concurrent-kl-summary.json`
- Flags: native server `--no-drafts --no-update-check --context 32768 --parallel 1` with `TF_QWEN4_LOGITS` dump; candidate server `--spec-mode mtp --allow-teacher-force --max-batch-size 8 --max-context-tokens 32768 --prefill-chunk-cold 8192 --prefill-chunk-mixed 1536`. Candidate tokens: canonical 288-token sequence; decode `prompt32 + generated[:255]` with `eval_start=31` (256 scored); prefill 256 tokens with `chunk_size=64`. Native decode: prompt32, `max_tokens=256`, temperature 0; native prefill: 256 tokens, `max_tokens=1`.
- **verify16:** native chain-verify probe (`qwen4-verify-probe`, `TF_QWEN4_LOGITS` dump) ran 16 iterations of a 16-token chain after a 32-token prompt prefill (256 verify rows total); candidate core `SF_STEP_VERIFY_REPLAY` with `row_counts=[16]`, `pos_offsets=[32]`, `RETURN_TOPK`, `top_k=64`, `aux_dir=none`. 256 rows compared, mean KL 1.52e-9, top-1 100%, zero missing support.
- **Concurrent c=1..8:** native server `--parallel N` with N concurrent identical requests (prompt32, `max_tokens=257`, temperature 0) vs candidate core ABI `SF_STEP_DECODE` with `num_slots=N`, `row_counts=[1]*N`, `RETURN_TOPK`, `top_k=64`, `aux_dir=none`. 256 decode steps per N; 256*N rows compared; mean KL 5.98e-8–1.55e-7, top-1 100%, zero missing support.
- **Prefill KL and precision separation:** candidate and native RC13 prefill both use the same text-prefill path (HC32 NAX/int8, GDN fp16 scan, QSA `nax_tile` bf16, router `f16_nax`, experts int8 W8/A8). The near-zero prefill KL confirms the candidate is **PRECISION-MATCHED to native TensorFold**; those paths are **CHECKPOINT-LOSSY relative to the BF16 checkpoint** (shared with native TensorFold), not SubFrame-only downgrades. See `PRECISION-MATRIX-MAC.md`.
- Regimes not covered by an independent KL run: vision prefill, DFlash2 draft, MTP (unreachable in this core configuration). Marked **unverified / FAIL** for the per-regime gate; the precision matrix covers them separately.

Replay:

```sh
# native decode/prefill with TF_QWEN4_LOGITS dump
tensorfold-native serve "$QWEN4_MODEL" --host 127.0.0.1 --port "$PORT_N" \
  --name qwen4-35b-a3b --no-drafts --no-update-check --context 32768 --parallel 1
# POST /v1/completions {"prompt": prompt32, "max_tokens": 256, "temperature": 0}
# POST /v1/completions {"prompt": prefill256, "max_tokens": 1, "temperature": 0}
# candidate teacher-force
subframe serve --core "$QWEN4_CORE" --model "$QWEN4_MODEL" --drafter "$QWEN4_DRAFTER" \
  --spec-mode mtp --host 127.0.0.1 --port "$PORT_C" --model-name qwen4-35b-a3b \
  --max-batch-size 8 --max-context-tokens 32768 \
  --prefill-chunk-cold 8192 --prefill-chunk-mixed 1536 --allow-teacher-force
# POST /v1/internal/teacher_force decode (token_ids=prompt32+generated[:255], eval_start=31)
# POST /v1/internal/teacher_force prefill (token_ids=prefill256, chunk_size=64)
# compute top-64 truncated KL with tail correction and fallback cand_min_log_prob - 2.0
```

## 3. Inkling-2-Mini

Independent reference: native TensorFold Inkling engine (instrumented only to dump logits; engine math unchanged). The candidate SubFrame core wraps the same native engine; decode and prefill logits matched exactly.

| Regime | Scored tokens | Top-k | Mean KL | p95 KL | p99 KL | Peak KL | Top-1 matches | Top-1 rate | Missing support (count / rows) | Finite | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| decode | 256 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| prefill | 256 | 64 | 0.0 | 0.0 | 0.0 | 0.0 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| verify16 | 256 | 64 | 1.2564085713292013e-13 | 0.0 | 1.1553425092676367e-12 | 2.546630504901448e-11 | 256 / 256 | 100.0% | 0 / 0 | true | PASS |
| concurrent c=1 | 256 | 64 | 0.0002635019867652292 | 0.000987860869832372 | 0.0017146243110267418 | 0.005820200284959592 | 256 / 256 | 100.0% | 253 / 181 | true | PASS |
| concurrent c=2 | 512 | 64 | 0.0002635019867652292 | 0.000987860869832372 | 0.0018290437810467442 | 0.005820200284959592 | 512 / 512 | 100.0% | 506 / 362 | true | PASS |
| concurrent c=3 | 768 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 768 / 768 | 100.0% | 759 / 543 | true | PASS |
| concurrent c=4 | 1024 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 1024 / 1024 | 100.0% | 1012 / 724 | true | PASS |
| concurrent c=5 | 1280 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 1280 / 1280 | 100.0% | 1265 / 905 | true | PASS |
| concurrent c=6 | 1536 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 1536 / 1536 | 100.0% | 1518 / 1086 | true | PASS |
| concurrent c=7 | 1792 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 1792 / 1792 | 100.0% | 1771 / 1267 | true | PASS |
| concurrent c=8 | 2048 | 64 | 0.0002635019867652292 | 0.001106766958279345 | 0.0018290437810467442 | 0.005820200284959592 | 2048 / 2048 | 100.0% | 2024 / 1448 | true | PASS |
| DFlash2/speculative vs plain | — | — | — | — | — | — | — | — | — | — | **PASS** (candidate draft == candidate plain; native draft == native plain) |
| vision | — | — | — | — | — | — | — | — | — | — | **UNVERIFIED / FAIL** |

Digests and flags:

- Candidate core dylib SHA-256 (rebuilt with test-only logit-dump hook; no math change): `7ed0f45f0de522cd236b0a686c714fffeea5fee78dc3249eed65691da22ebf19`
- Candidate core dylib pre-hook SHA-256: `1123440a6feb946c347a68d0ab393062a6201314e3e70cd44a2cda1269106d85`
- Candidate source `tools/chat/inkling2-mini/subframe/src/core.zig` SHA-256: `44ba77823476727e7a8001312a39bb3b80fd8e1d851cad33696b4c489ddd77ec`
- Reference binary SHA-256 (instrumented logit dump): `9efeb0124aab970fcba41eb53acaabd347f1a6108ad4174c08bd0a12aa535985`
- Reference verify harness test binary SHA-256 (`test-inkling2-metal-host`): `79eb81b5db0767b99b72a40854914b04b4549b15b286c778d9ea7807fa0fab11`
- Reference binary original SHA-256 (before logit dump): `1edce9eed9dba0c2f7e75ea2ac96103dce53fca2291cbc0011cadd41e00d4439`
- Commit SHA: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`
- Summary receipts: `tools/subframe/receipts/inkling-kl-summary.json` (decode/prefill), `tools/subframe/receipts/inkling-verify16-kl-summary.json`, `tools/subframe/receipts/inkling-concurrent-kl-summary.json`
- Flags: native server `--no-drafts --no-update-check --context 131072 --parallel 1` with `TF_INKLING2_LOGITS`/`TF_INKLING2_META` dumps; native prefill used `TF_INKLING2_FORCE_ALL=1` to dump all 256 prompt rows (the normal server computes only the last prompt row). Candidate `subframe kl-eval --core "$INKLING_CORE" --ref-core "$INKLING_CORE" --model "$INKLING_MODEL" --mode prefill|decode --tokens-file ... --top-k 64` with `TF_INKLING2_LOGITS` dump; the candidate rows were taken from the first (candidate) run and compared against the native dump, not against the second (self) run.
- **decode:** native prompt `[t0]`, `max_tokens=256`, temperature 0; candidate `decode` on `[t0] + generated[:255]` (256 tokens). 256 rows compared, exact match.
- **prefill:** native prompt 256 canonical tokens, `max_tokens=1`, `TF_INKLING2_FORCE_ALL=1`; candidate `prefill` on the same 256 tokens with `--chunk-size 256`. 256 rows compared, exact match.
- **verify16:** native test harness (`TF_INKLING2_METAL_DIR`, `TF_INKLING2_VERIFY_DUMP`) ran 16 iterations of a 16-token chain after a 32-token prompt prefill (256 verify rows total); candidate core `SF_STEP_VERIFY_REPLAY` with `row_counts=[16]`, `pos_offsets=[32]`, `RETURN_TOPK`, `top_k=64`, `aux_dir=none`. 256 rows compared, mean KL 1.26e-13, top-1 100%, zero missing support.
- **Concurrent c=1..8:** native server `--parallel N` with N concurrent identical requests (prompt32, `max_tokens=257`, temperature 0) vs candidate core ABI `SF_STEP_DECODE` with `num_slots=N`, `row_counts=[1]*N`, `RETURN_TOPK`, `top_k=64`, `aux_dir=none`. 256 decode steps per N; 256*N rows compared; mean KL 0.0002635, top-1 100%, finite.
- **DFlash2/speculative vs plain:** candidate server with `--drafter "$INKLING_DRAFTER" --spec-mode draft` vs `--spec-mode off` produced identical text; native server with `--drafter "$INKLING_DRAFTER"` vs `--no-drafts` produced identical text. Candidate vs native text differed only because the candidate server tokenized the prompt differently (88 vs 32 prompt tokens), not because of the drafter; the target verify16 and concurrent regimes above are the independent KL evidence.
- **vision:** no independent reference run was produced; the precision matrix covers the vision tower separately. Reported **unverified / FAIL** for the per-regime gate.

Replay:

```sh
# native prefill (all rows) and decode
TF_INKLING2_LOGITS=native_prefill.bin TF_INKLING2_META=native_prefill.bin.meta TF_INKLING2_FORCE_ALL=1 \
  tensorfold-native serve "$INKLING_MODEL" --host 127.0.0.1 --port "$PORT" \
  --name Inkling-2-Mini --no-drafts --no-update-check --context 131072 --parallel 1
# POST /v1/completions {"prompt": tokens256, "max_tokens": 1, "temperature": 0}
TF_INKLING2_LOGITS=native_decode.bin TF_INKLING2_META=native_decode.bin.meta \
  tensorfold-native serve "$INKLING_MODEL" --host 127.0.0.1 --port "$PORT" \
  --name Inkling-2-Mini --no-drafts --no-update-check --context 131072 --parallel 1
# POST /v1/completions {"prompt": [t0], "max_tokens": 256, "temperature": 0}
# candidate logits via kl-eval (first run = candidate; compare to native dump, not to the second run)
TF_INKLING2_LOGITS=cand_prefill.bin subframe kl-eval --core "$INKLING_CORE" --ref-core "$INKLING_CORE" \
  --model "$INKLING_MODEL" --mode prefill --tokens-file tokens256.json --chunk-size 256 --top-k 64
TF_INKLING2_LOGITS=cand_decode.bin subframe kl-eval --core "$INKLING_CORE" --ref-core "$INKLING_CORE" \
  --model "$INKLING_MODEL" --mode decode --tokens-file decode_tokens256.json --top-k 64
# compute top-64 truncated KL with tail correction and fallback cand_min_log_prob - 2.0
```

## 4. KnowLine-4B (rebuilt core, F32 softmax P)

Independent reference: MLX bf16 (`serve_mlx.py` + mlx_lm Qwen3.5) vs the rebuilt SubFrame core (`libknowline_core.dylib`, SHA-256 `bacd38549204235a19de58f4c40f98b9e3e2b2eb4a3168161e5ea15d8822904e`). The core now keeps softmax `P` in F32 before PV for `rows > 8`, matching MLX SDPA and the `rows <= 8` decode path.

### 4.1 Corpus label parity (54 questions / 375 label entries)

- Same top answer: **54/54**; expected answers right: **52/53** (same as MLX); deterministic: True.
- Max |Δp| per question: median **0.0002**, p90 **0.0053**, max **0.0310**.
- KL(reference || core): mean **0.00012**, max **0.00193**.
- Median decision latency: **69 ms**, p90 74 ms, max 576 ms (long prompt); loaded 9.10 GiB, peak 9.20 GiB. Well under the 137 ms target.
- Receipts: `tools/decide/knowline/macos/subframe/receipts/subframe-bf16.json` (SHA-256 `eb8cf955a9868e016ed9c0557f208d17c808812092b506545ad191a51c6dad77`), `mlx-bf16-ref.json` (SHA-256 `7704c8d953ca82aca88165e70bbb2a0f948ea43d6b259ba09f00a464885d43f3`), `corpus-compare.md`, `bench.md`.

### 4.2 Token-level independent KL (top-64 truncated, tail correction, fallback `cand_min_log_prob - 2.0`)

| Regime | Scored tokens | Top-k | Mean KL | p95 KL | p99 KL | Peak KL | Top-1 matches | Top-1 rate | Missing support (count / rows) | Finite | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| prefill (`rows > 8`) | 512 | 64 | 0.0008705628092155292 | 0.0020677006036918365 | 0.0028319364550751028 | 0.0035569117087200326 | 496 / 512 | 96.875% | 676 / 432 | true | PASS |
| decode (`rows <= 8`) | 256 | 64 | 0.0010038425498800627 | 0.002289573090983138 | 0.00276744119575333 | 0.0037580546442312042 | 250 / 256 | 97.65625% | 350 / 215 | true | PASS |
| verify / commit / rollback | — | — | — | — | — | — | — | — | — | — | **UNVERIFIED / FAIL** |

Digests and flags:

- Core dylib SHA-256: `bacd38549204235a19de58f4c40f98b9e3e2b2eb4a3168161e5ea15d8822904e`
- `knowline.metal` SHA-256: `47c612fafb69c0daa72d7f2be8de7e08af4275a7001f3e04e6f07e7c355da2bd`
- `forward.zig` SHA-256: `4a48b01717cf3a0ef8947d17b3b552743e3cef56a63be92efc8b1ec2b6961aa9`
- `core.zig` SHA-256: `750177e9de211dff0d039ef8087f7a8b29517c9a9ac1f0e88188db409bd79941`
- `knowline-kl-token-summary.json` SHA-256: `a078dcecd10efb5aae04ff9937d3a6b3e2b5990b1e66318202563c304be51fc7` (also at `tools/subframe/receipts/knowline-kl-token-summary.json`)
- `knowline-corpus-parity-summary.json` at `tools/subframe/receipts/knowline-corpus-parity-summary.json`
- `corpus.json` SHA-256: `f3840a37747338df814891202a87146a84dce2f7228a8bd1d488c878537819fd`
- Commit SHA: `bbac75701af0e6760b5fcedee3c2ca980ce6d602` (audited HEAD before the Round 2 receipt commit)
- Flags: canonical 512-token sequence for prefill (512 scored rows); canonical 256-token sequence for decode (256 scored rows); `SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK` (prefill also `SF_STEP_FLAG_ALL_ROW_LOGITS`), `top_k=64`; MLX reference uses the same token IDs and `CastRMSNorm`/tied-head path.
- **Precision:** the Round 2 fix removes the prior BF16-P LOSSY path; attention prefill `rows > 8` now keeps P F32 before PV, so KnowLine-4B has **0 LOSSY** dispatch paths. The token-level KL/top-1 thresholds pass on both prefill and decode.
- **verify / commit / rollback:** no independent MLX or PyTorch reference receipt was produced for this regime. Reported **unverified / FAIL**.

Replay:

```sh
# corpus parity (rebuilt core)
python3 -I tools/decide/knowline/macos/subframe/bench_subframe.py /tmp/knowline-subframe.json \
  --front-end "$KNOWLINE_WEIGHTS" --core tools/decide/knowline/macos/subframe/zig-out/lib/libknowline_core.dylib
python3 -I tools/decide/knowline/macos/bench.py compare \
  tools/decide/knowline/macos/subframe/receipts/mlx-bf16-ref.json /tmp/knowline-subframe.json
# token-level independent KL (core vs MLX bf16, prefill 512 tokens / decode 256 tokens, top_k 64)
# uses the core ABI (SF_STEP_PREFILL|ALL_ROW_LOGITS, SF_STEP_DECODE) and the MLX text_model forward;
# estimator: top-64 truncated KL with tail correction and fallback cand_min_log_prob - 2.0.
```

## 5. Muse-Glimmer-1.5-30B-NVFP4 (R8A)

Independent reference: MLX custom Muse-Glimmer forward (NVFP4 weights dequantized with `mx.quantized_matmul`/`mx.dequantize`, group_size=16, bits=4, mode=nvfp4, global_scale=scale2*6*448; BF16 activations; FP32 accumulation; BF16 logits; FP32 softcap → BF16), validated against a NumPy float32 reference (token 3668: KL 0.00213527, top-1 match) and against the core (KL 0.000548563, top-1 match). Frozen receipts: `tools/chat/muse-glimmer-30b/receipts/kl-independent-regimes.json` (SHA-256 `6b542f045014d37d2f4971ed32ab85590d2932acdacdbac4690e6a324cc0bec2`) and `precision-matrix.json` (SHA-256 `0e505321aa07425166d044f14f332ba0afbc2332a6b8ea8c2fb147123c4fee0d`). Core binary SHA-256 `856bac6e77361dbe579a1856af3e70ea231b5d7e7072d9b2d845abda66eaac53`; artifact commit `dfb3c47ea50f46a5e4733018971bef1f2ef8cbbe`; checkpoint revision `10be8b0abc62ea899ac715f7d9ad29517b203604`; token sequence SHA-256 `d4a544f92f1a4f818766d344fe8b52512c633acb67ac1ceb382df82fa9ea8298`. Estimator: top-64 truncated KL with tail correction, fallback `cand_min_log_prob - 2.0`, direction KL(reference || candidate), `eval_start=32`. Self-consistency `kl-eval --core X --ref-core X` receipts are excluded.

| Regime | Scored tokens | Top-k | Mean KL | p99 KL | Peak KL | Top-1 matches | Top-1 rate | Rows ≥0.01 | Finite | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| decode M=1 | 256 | 64 | 0.0006555698357810702 | 0.005091353622018745 | 0.010303949468436272 | 249 / 256 | 97.265625% | 1 | true | PASS |
| boundary M=7 | 259 | 64 | 0.0007055672927654184 | 0.005023251018294999 | 0.006834481905058891 | 253 / 259 | 97.6834% | 0 | true | PASS |
| boundary M=8 | 256 | 64 | 0.0006708443809078431 | 0.005322905269931222 | 0.007187010540682651 | 250 / 256 | 97.65625% | 0 | true | PASS |
| boundary M=16 | 256 | 64 | 0.0007291130666191781 | 0.006073452780727883 | 0.007400718422897792 | 251 / 256 | 98.046875% | 0 | true | PASS |
| boundary M=17 | 272 | 64 | 0.0006096581772039953 | 0.005164198642391895 | 0.007395443995082247 | 266 / 272 | 97.7941% | 0 | true | PASS |
| prefill M=256 | 256 | 64 | 0.0006474244752206078 | 0.0052984548408301375 | 0.007395443995082247 | 250 / 256 | 97.65625% | 0 | true | PASS |
| concurrent c=1 | 256 | 64 | 0.0006555698357810702 | 0.005091353622018745 | 0.010303949468436272 | 249 / 256 | 97.265625% | 1 | true | PASS |
| concurrent c=2 | 512 | 64 | 0.0006692066118976749 | 0.005288544069904419 | 0.00795248788816466 | 500 / 512 | 97.65625% | 0 | true | PASS |
| concurrent c=4 | 1024 | 64 | 0.0006876538730374929 | 0.0059071212784942255 | 0.010671853481356734 | 1008 / 1024 | 98.4375% | 1 | true | PASS |
| concurrent c=8 | 2048 | 64 | 0.0006991281005810433 | 0.005854027300256113 | 0.019368992296797186 | 2017 / 2048 | 98.4863% | 2 | true | PASS |

Dispatch-path aggregates: decode M=1 256 rows, mean 0.0006556, top-1 97.27%; batched decode M=2..16 (M=7/8/16) 771 rows, mean 0.0007019, top-1 97.80%; prefill M>16 (M=17/256) 528 rows, mean 0.0006280, top-1 97.73%; concurrent c=1..8 3,840 rows, mean 0.0006892, top-1 98.28%; fallback `mg_gemm_nvfp4` not exercised (unreachable; precision-matched by construction). Overall: **5,395 scored tokens, mean KL 0.0006834024434552382, top-1 98.1094% (5,293/5,395), finite, gate PASS**; five isolated token rows ≥0.01 (peak 0.019369), no failing dispatch path.

---

## 6. Gate summary

| Core | Regime | Mean KL | Top-1 | Threshold result |
| --- | --- | ---: | ---: | --- |
| qwen3.8-27b | decode | 0.0009216 | 97.66% | PASS |
| qwen3.8-27b | prefill | 3.44e-14 | 100.0% | PASS |
| qwen3.8-27b | verify16 | 0.0013155 | 96.875% | PASS |
| qwen3.8-27b | concurrent c=1..8 | 0.0 | 100.0% | PASS |
| qwen4-35b-a3b | decode | 0.0048910 | 98.4375% | PASS |
| qwen4-35b-a3b | prefill | 2.219e-9 | 100.0% | PASS (PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16) |
| qwen4-35b-a3b | verify16 | 1.523e-9 | 100.0% | PASS |
| qwen4-35b-a3b | concurrent c=1..8 | 5.98e-8–1.55e-7 | 100.0% | PASS |
| Inkling-2-Mini | decode | 0.0 | 100.0% | PASS |
| Inkling-2-Mini | prefill | 0.0 | 100.0% | PASS |
| Inkling-2-Mini | verify16 | 1.256e-13 | 100.0% | PASS |
| Inkling-2-Mini | concurrent c=1..8 | 0.0002635 | 100.0% | PASS |
| Inkling-2-Mini | DFlash2/speculative vs plain | — | — | **PASS** (draft == plain on candidate and native) |
| Inkling-2-Mini | vision | — | — | **UNVERIFIED / FAIL** |
| KnowLine-4B | prefill (token-level, 512) | 0.0008706 | 96.875% | PASS |
| KnowLine-4B | decode (token-level, 256) | 0.0010038 | 97.656% | PASS |
| KnowLine-4B | corpus label parity (54 questions) | 0.00012 | 100.0% | PASS |
| KnowLine-4B | verify / commit / rollback | — | — | **UNVERIFIED / FAIL** |
| Muse-Glimmer-1.5-30B-NVFP4 | decode M=1 | 0.0006556 | 97.27% | PASS |
| Muse-Glimmer-1.5-30B-NVFP4 | M=7/8/16/17 boundaries | 0.0006097–0.0007291 | 97.66–98.05% | PASS |
| Muse-Glimmer-1.5-30B-NVFP4 | prefill M=256 | 0.0006474 | 97.66% | PASS |
| Muse-Glimmer-1.5-30B-NVFP4 | concurrent c=1..8 | 0.0006556–0.0006991 | 97.27–98.49% | PASS |
| Muse-Glimmer-1.5-30B-NVFP4 | overall (5,395 tokens) | 0.0006834 | 98.11% | PASS |

**Overall independent-KL gate: FAIL** because several distinct dispatch regimes still have no independent reference receipt: qwen4 vision prefill / DFlash2 draft / MTP (MTP unreachable), Inkling vision, KnowLine verify/commit/rollback, qwen38 vision (not wired) / MTP tree beyond verify16. All listed numeric regimes pass the thresholds; qwen4 prefill is PRECISION-MATCHED to native TensorFold and CHECKPOINT-LOSSY relative to the BF16 checkpoint (shared with native TensorFold, not a SubFrame-only downgrade).
