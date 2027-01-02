# R-GATE Precision Matrix — Mac SubFrame Metal Zig Cores

Date: 2027-01-02. Branch: `feat/subframe-mac-integration`. Commit: `bbac75701af0e6760b5fcedee3c2ca980ce6d602`.
Hardware: Apple M5 Ultra (96 GiB unified memory), macOS 27.3.1. All live Metal runs serialized with the host GPU lock.

Scope: the four integrated SubFrame Metal Zig cores:

| Core | SubFrame core | Engine / reference tree |
| --- | --- | --- |
| qwen3.8-27b | `tools/chat/qwen38-27b/subframe/src/core.zig` | TensorFold qwen27 tree (pinned checkout) |
| qwen4-35b-a3b | `tools/chat/qwen4-35b/recipe/src/qwen4_subframe_core.zig` | TensorFold RC13 qwen4 tree (pinned checkout) |
| Inkling-2-Mini | `tools/chat/inkling2-mini/subframe/src/core.zig` | Inkling recipe engine (TensorFold Metal, pinned checkout) |
| KnowLine-4B | `tools/decide/knowline/macos/subframe/src/core.zig` | MLX bf16 reference (`serve_mlx.py` + mlx_lm Qwen3.5) |

Engine paths below are relative to the pinned engine checkout; checkpoint paths are relative to the model directory.
Verdicts are per dispatch, not pooled across regimes.

## Verdict legend

- **LOSSLESS** — byte-exact or same-format arithmetic with no precision reduction on that path.
- **PRECISION-MATCHED** — same precision regime as the native/reference engine at the same checkpoint; reduction order may differ, no dtype downgrade.
- **LOSSY** — a reachable dispatch reduces activation, weight, probability, or state precision relative to the reference. **Silent downgrades are flagged explicitly.**
- **CHECKPOINT-LOSSY** — quantization loss in the checkpoint or load conversion, reported separately from dispatch precision.
- **N/A** — path not reachable or not implemented in the SubFrame core.

---

## 1. qwen3.8-27b

Checkpoint: MLX affine 4-bit, group 64 (`checkpoint/config.json`); 2180 tensors (498 packed U32 codes + 1682 BF16 scales/biases/norms/conv/vision). Drafter: separate BF16 DFlash2 checkpoint, loaded as `prepared_q4_reference` (BF16→q4/g64 requantization on load).

### 1.1 Checkpoint and loader

| Area | Regime | Stored → loaded → compute | Verdict | Notes / refs |
| --- | --- | --- | --- | --- |
| Target checkpoint | all | MLX affine q4/g64 | **CHECKPOINT-LOSSY** | Lossy vs BF16; shared with native reference at same checkpoint. `checkpoint/config.json` |
| Target loader | all | byte-preserving repack into lane/reg layout; no dequant/requant | **LOSSLESS** relative to checkpoint; **PRECISION-MATCHED** to native | `engine/zig/src/families/qwen27/projection.zig:61-190,191-247`; `gpu_weights.zig:287-334` |
| Drafter loader | all draft blocks | BF16 → q4/g64 affine on load (`prepared_q4_reference`) | **CHECKPOINT/LOAD LOSSY** (BF16→q4/g64); **PRECISION-MATCHED** to native engine | `engine/zig/src/families/qwen27/dflash/runtime_backend.zig:110-145`; `affine4.zig:24-114` |
| ANE fp16 MLP share | — | disabled (`default_columns=0`) | **N/A** | `ane_policy.zig:3,13-15`; `model.zig:138-140` |
| Vision tower | — | not wired (`SF_VISION_NONE`, `vision_encode=null`) | **N/A / unsupported** | `tools/chat/qwen38-27b/subframe/src/core.zig:489,1882-1883` |

### 1.2 Per-layer / per-dispatch matrix

| Layer / op | Guard / regime | Stored → loaded → compute weight | Activation | Accum / output | Scale / rounding | KV / state | Source refs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model.embed_tokens` | all M | MLX q4/g64 U32 + BF16 scales/biases; borrowed, no repack | bf16 | fp32 `scale*code+bias`, one bf16 round | BF16 scale/bias→fp32; code exact | — | `glue_gpu.zig:embedding`; `glue.metal:q27_embed`; `gpu_weights.zig:306` | **PRECISION-MATCHED** (checkpoint q4/g64) |
| RMSNorm (input/post/final) | all M | BF16 gain, borrowed | bf16 in/out | fp32 square sum, `rsqrt(total/K+eps)`, bf16 round; residual add bf16 | BF16 gain; fp32 eps | — | `forward.zig:pre/post/finish`; `quant_gpu.zig:311-321`; `glue.metal:q27_norm`; `norm_xs.metal` | **PRECISION-MATCHED** |
| GDN head norm | all M | BF16 `[128]`, borrowed | bf16 | fp32 square sum, rsqrt, normalized bf16, fp32 SiLU, bf16 out | BF16 norm weight | — | `glue.metal:q27_gdn_post`; `deltanet.metal:tf_delta_gdn_post_body`; `gdn.zig:180-186` | **PRECISION-MATCHED** |
| `q_norm`, `k_norm` | all M | BF16 `[256]`, borrowed | bf16 | fp32 square sum, `precise::rsqrt`, normalized bf16, gain multiply | BF16 gain; prompt qk eps `1e-6/128` | — | `attention.zig:preprocess`; `glue.metal:q27_head_norm`; `prompt_glue.metal:q27_prompt_qk` | **PRECISION-MATCHED** |
| All projections (GDN qkv/z/a/b/out, attn q/k/v/o, MLP gate/up/down, LM head) | decode M=1..8, verify M≤16/slot, prefill M≤2048, MTP verify M≤16/slot | MLX q4/g64 U32 + BF16 scales/biases; byte-preserving repack; `tf_lane_reg` / `simd_qmm` / `simd_qmm_bits` / `tf_row_projection` | bf16 input rows; group sums fp32 | codes exact; fp32 tensor-op accumulation; scales/biases BF16→fp32 FMA; bf16 output | one bf16 store | — | `projection.zig:61-190,191-247`; `gpu_weights.zig:101-201,287-334`; `quant_gpu.zig:151-298`; `lane_projection.metal`; `simd_qmm.metal`; `simd_qmm_bits.metal`; `row_projection.metal` | **PRECISION-MATCHED** (checkpoint q4/g64) |
| `lm_head` logits | decode/prefill/verify/MTP | q4/g64 repacked | bf16 hidden | fp32 accumulation, bf16 logits | bf16 store | — | `forward.zig:finish`; `core.zig:832-856,888-944`; `tree_round.metal`; `bf16_topk.metal` | **PRECISION-MATCHED** |
| Attention q/k/v projections | all M | q4/g64 repacked | bf16 | fp32 acc, bf16 | bf16 | — | `decode_round.zig:attentionForward`; `attention.zig:288-340` | **PRECISION-MATCHED** |
| M-RoPE | all M | BF16 q_norm/k_norm | bf16 | fp32 angle, cos/sin, bf16 store | bf16 | — | `attention.zig:preprocess`; `glue.metal:q27_rope` | **PRECISION-MATCHED** |
| Attention prompt (M>1, streams=1) | `prompt && promptPipelines != null && (shared_prefix || !units) && streams==1` | Q/K/V bf16 | bf16 Q/K/V | bf16×bf16→fp32 scores; softmax `fast::exp2`; P stored fp16; fp16 P × bf16 V → fp32; merge fp32; output bf16 | fp16 P, fp32 O, bf16 out | KV **bf16** | `attention.zig:288-367`; `attention_prompt.metal:q27_attn_prompt/merge` | **PRECISION-MATCHED** (native prompt path; fp16 P is native) |
| Attention decode/verify/tree | otherwise (`treeRows`) | Q/K/V bf16 | bf16 Q/K/V | bf16×bf16→fp32 scores; `fast::exp`; P fp16; fp16 P × bf16 V → fp32; merge fp32; output bf16 | fp16 P, fp32 O, bf16 out | KV **bf16** | `attention.zig:369-410`; `attention_mpp.metal:q27_attn_prefix/tail/merge` | **PRECISION-MATCHED** (native decode path; fp16 P native) |
| Attention output gate | all M | BF16 q_gate | bf16 | `q27_round(1/(1+exp(-gate)), bf16)` then multiply, bf16 out | bf16 sigmoid rounding | — | `attention.zig:encode`; `glue.metal:q27_gate`; `attention_mpp.metal:merge` | **PRECISION-MATCHED** |
| KV cache write/read/keep | all M | — | — | byte copies of BF16 bits; no conversion | — | **BF16** | `decode_round.zig:483-...`; `attention_io.metal`; `attention.zig:keep,412-430` | **LOSSLESS** |
| GDN in_proj qkv/z/b/a/out | all M | q4/g64 repacked | bf16 | fp32 acc, bf16 | bf16 | — | `gpu_weights.zig:125-144,203-285`; `gdn_hook.zig:forward,refs`; `forward.zig:post` | **PRECISION-MATCHED** |
| GDN conv1d | all M | BF16 `[10240,4,1]`, borrowed/row-block copy | bf16 | fp32 conv sum, bf16 rounding; sigmoid bf16; SiLU bf16 | bf16 per tap/activation | conv history **bf16** | `deltanet.metal:tf_delta_gdn_pre_body`; `prompt_state.metal:q27_prompt_conv`; `gdn_contract.zig:Bytes` | **PRECISION-MATCHED** |
| GDN A_log/dt_bias | all M | BF16 `[48]`, borrowed | bf16 | `exp(-exp(A_log)*softplus(a+dt_bias))` fp32; softplus bf16-rounded decode; prompt `precise::exp` | bf16 A_log/dt; fp32 decay | decay **fp32** | `deltanet.metal`; `prompt_glue.metal:q27_prompt_decay`; `gdn_contract.zig:Bytes` | **PRECISION-MATCHED** |
| GDN preprocess (conv+gate+decay) | decode/verify | `tf_delta_gdn_pre` / `pre_step4` | bf16 | fp32 conv sum; bf16 rounded; sigmoid bf16; SiLU bf16; decay fp32; mixing bf16 | bf16 rounding points | history bf16 | `deltanet.metal`; `gdn.zig:122-140`; `gdn_pool_gpu.zig:165-208` | **PRECISION-MATCHED** |
| GDN tree/chain/replay state | decode/verify/MTP | `tf_delta_gdn_tree`, `tree_slots_{1,2,4,8,16}`, `chain`, `chain_wide`, `replay` | bf16 q/k/v/mixing | **fp32 state**; `simd_sum`/`simd_shuffle_xor`; bf16 output | fp32 state arithmetic; bf16 output | **recurrent fp32**; conv bf16 | `deltanet.metal`; `deltanet_slots.metal`; `gdn_contract.zig:Bytes`; `gdn_pool_gpu.zig:152-208,225-272` | **PRECISION-MATCHED** |
| GDN post (norm + SiLU gate) | all M | BF16 norm | bf16 | fp32 square sum, rsqrt, normalized bf16, fp32 SiLU, bf16 out | bf16 normalized rounding | — | `deltanet.metal:tf_delta_gdn_post_body`; `glue.metal:q27_gdn_post`; `gdn.zig:180-186` | **PRECISION-MATCHED** |
| GDN conv commit/publish/clear | commit/reset | — | — | byte copies of state/conv words; zeroes | — | fp32 state / bf16 conv | `deltanet.metal`; `gdn_pool_gpu.zig:225-285` | **LOSSLESS** |
| MLP gate/up (fused) | all M | q4/g64 repacked | bf16 | fp32 acc; `q27_mlp_xs`: fp32 SiLU*up → bf16; group sum fp32 | bf16 activation | — | `gpu_weights.zig:203-285`; `quant_gpu.zig:358-368`; `mlp_xs.metal`; `glue.metal:q27_mlp` | **PRECISION-MATCHED** |
| MLP down_proj | all M | q4/g64 repacked | bf16 activated | fp32 acc, bf16 | bf16 | — | `forward.zig:post`; `quant_gpu.zig:151-217` | **PRECISION-MATCHED** |
| Router / experts | — | dense model; `num_experts != 0` rejected | — | — | — | — | `config.zig:parse` | **N/A** |
| Drafter linears (47) | all draft blocks | BF16 → q4/g64 on load; lane/reg layout | bf16 | fp32 acc, bf16 | BF16 scale/bias; codes exact | — | `core.zig:1665`; `runtime_model.zig:30-68`; `runtime_backend.zig:110-145`; `affine4.zig:24-114`; `affine4_lane.zig:11-32` | **PRECISION-MATCHED** to native; **CHECKPOINT/LOAD LOSSY** BF16→q4/g64 |
| Drafter norms/convs/RoPE/SwiGLU | all draft blocks | BF16 | bf16 | fp32 stats/acc; bf16 rounding | bf16 | — | `runtime_callbacks.zig`; `draft_ops.metal` | **PRECISION-MATCHED** |
| Drafter attention | all draft blocks; `keys > 1024` split | Q/K/V bf16 | bf16 | fp32 scores/softmax, fp32 output, bf16 out | fp32 softmax, bf16 out | rolling K/V **bf16** | `runtime_context.zig:attention`; `shared_attention.metal`; `caches.zig:newCaches` | **PRECISION-MATCHED** |
| Drafter codebooks | selector edges | BF16 borrowed | — | f64 dot over rank 256 | exact BF16→f64 | — | `selector.zig:edges/native`; `weights.zig:load` | **PRECISION-MATCHED** |
| Drafter head | draft block rows | target q4/g64 LM head | bf16 | fp32 acc, bf16 logits | bf16 | — | `runtime_callbacks.zig:head`; `runtime_head.zig:spans/width`; `bf16_topk.metal` | **PRECISION-MATCHED** |
| Drafter selector tree | `nodes ≤ 63`, `children ≤ 16`, `topk ≤ 16` | host | — | f64 softmax/logsumexp; BF16 codebook edges | f64 | — | `selector.zig:propose/expand/edges` | **PRECISION-MATCHED** |
| Drafter KV append | committed taps | — | — | BF16 bit copy | — | BF16 | `runtime_context.zig:appendRows`; `shared_attention.metal:tf_lane_append_kv` | **LOSSLESS** |
| KV cache storage | per slot/layer | — | — | BF16 (2 bytes/elem) | — | **BF16** | `decode_round.zig:483-...`; `attention.zig:Cache` | **PRECISION-MATCHED** |
| Recurrent state storage | per slot/GDN layer | — | — | fp32 state; bf16 conv history | — | **fp32 state / bf16 conv** | `gdn_pool.zig:Budget.init`; `gdn_contract.zig:Bytes` | **PRECISION-MATCHED** |
| `slotCloneCow` | exact prefix only | — | — | byte-exact blit of GDN state/conv, KV rows, taps; `SF_ERR_STATE_NOT_REPLAYABLE` on partial prefix | — | exact | `core.zig:621-670`; `snapshot.zig:205-250` | **LOSSLESS** |
| `slotSnapshot` | no pending verify | — | — | byte-exact blit | — | exact | `core.zig:672-694`; `snapshot.zig:205-233` | **LOSSLESS** |
| `slotCommitBatch` | pending verify | — | — | host keep: GDN replay fp32 state, attention BF16 gather/scatter | — | — | `core.zig:696-768`; `decode_round.zig:287-323` | **PRECISION-MATCHED** |
| `slotRollback` | slot active | — | — | byte-exact restore; does not restore drafter state | — | exact | `core.zig:770-797`; `snapshot.zig:242-250` | **LOSSLESS** (precision); drafter-state gap noted |
| `draftCloneSlot` / `draftAbsorb` / `draftPropose` | exact prefix / taps / per slot | — | — | byte-exact `@memcpy`; BF16 tap bytes; selector f64 | — | — | `core.zig:1743-1841,1283-1394`; `tap_gather.zig`; `tap_ring.zig` | **LOSSLESS / PRECISION-MATCHED** |
| Host argmax / top-k / tree | decode/verify/MTP | — | — | BF16 logits read as u16, exact `<<16`; host heap; `sum_exp`/`lse` f64 | f64 lse extra | — | `core.zig:832-856,888-944`; `tree_round.metal`; `tree_round.zig:oracle/decode` | **PRECISION-MATCHED** |
| MTP verify/commit | single-slot ≤64 rows fused; multi-slot oracle | — | — | BF16 logits; fused GPU matcher or host oracle | — | — | `core.zig:1573-1655`; `decode_round.zig:325-384`; `tree_round.zig` | **PRECISION-MATCHED** |

### 1.3 Silent downgrade audit

**No reachable M-dependent precision downgrade found.** Checked thresholds 7/8/9/16/17/128/256/512/2048: `tile_qmm.encodeTwin` (`window_rows=8`) is not imported by qwen27; `simd_qmm`/`simd_qmm_bits` switch scalar/MMA tiles without dtype change; `quant_gpu` `longKey` switches row count only; `gpu_frame.small_rows` swaps identical scratch banks; MTP verify rows ≤16/slot; KV BF16 and recurrent state fp32 at all M; activation bf16 at all M; drafter `prepared_q4_reference` is M-independent; ANE off; vision not wired.

**Caveats (not precision downgrades):** `slotCloneCow` rejects partial prefixes; `slotRollback` does not restore drafter state; `slotCommitBatch` does not absorb taps; vision not wired; `CAPTURE_PHASE`/`DETERMINISTIC` flags accepted but ignored.

---

## 2. qwen4-35b-a3b

Checkpoint: EXL3 4.08 bpw average (30,720 expert tensors 4-bit, 260 non-expert 6-bit, LM head 8-bit). MTP unreachable in this core configuration (`options.mtp=false`; checkpoint MTP tensors unloaded).

### 2.1 Verdict summary (per area / regime)

| Area | Regime | Verdict | Notes / refs |
| --- | --- | --- | --- |
| Checkpoint EXL3 quantization | all weights | **CHECKPOINT-LOSSY** | 4.08 bpw average; separate from engine verdicts. `checkpoint/quantization_config.json:2-12,263-366,1090691-1090724` |
| Embeddings | all M | **LOSSLESS** | BF16 table/copy. `checkpoint/quantization_config.json:14-24`; `engine/zig/src/families/qwen4/metal_gpu.zig:360-365` |
| Norms | all M | **PRECISION-MATCHED / LOSSLESS** | fp16/BF16 gamma widened to f32, centered `1+gamma`; f32 accum → bf16 output. `device_weights.zig:14-18,105-122` |
| HC32 decode/verify | M=1–128 | **LOSSLESS / PRECISION-MATCHED** | fp32 exact; default fuse disables `boundary1`/`hc32Route`. `metal_units.zig:39`; `metal_hc32.zig:13-14`; `metal_hc32_verify.zig:6-16,93-130` |
| HC32 text prefill | M<512, M≥512 | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16** | Same RC13 prefill path as native TensorFold (candidate prefill KL vs native RC13 prefill 2.219e-9, top-1 100%); M<512 NAX fp16 hi+lo split; M≥512 int8 H/W/UP/ACT + bf16 mixed. `metal_hc32_prefill.zig:172-204,230-252,264-285,308-343,362-430`; `kernels/metal/qwen4/hc32_nax.metal:5-7`; `hc32_nax_i8.metal:17-19` |
| HC32 vision prefill | `prompt_order=false` | **PRECISION-MATCHED / LOSSLESS** | fp32 `q4p_hpre`/`q4p_hdown16`/`q4p_hmix`. `metal_gpu.zig:307-333`; `metal_hc32_prefill.zig:241-262,319-343,405-430` |
| GDN decode/verify | M=1, batched, replay | **LOSSLESS / PRECISION-MATCHED** | f32 state, bf16 xq, f32 accum → bf16. `metal_gpu.zig:615-748`; `metal_gdn.zig:201-258`; `kernels/metal/qwen4/gdn_batch1.metal:29-117,139-253` |
| GDN text prefill | `prompt_order`, all M | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16** | Same RC13 prefill path as native TensorFold; fp16 `gin_qk`/`w_wy`/`u_wy`/`b_wy`/`sht`/`ut`; state rounded to half for `W@S^T`. `metal_gpu.zig:711-720`; `kernels/metal/qwen4/gdn_scan.metal:10,68,86-87,129-131,205,228,285,305-306,333,348,372-375,388` |
| GDN vision prefill | `prompt_order=false` | **PRECISION-MATCHED / LOSSLESS** | `qwen4_gdn_prompt` f32 state/bf16 xq. `metal_gpu.zig:722-731`; `kernels/metal/qwen4/gdn_prompt.metal:21-129` |
| QSA decode/verify/batch | M=1, 2–16, 2–32 streams | **LOSSLESS / PRECISION-MATCHED** | bf16 Q/K/V, f32 scores/softmax → bf16. `metal_attention.zig:525-560`; `metal_attention_verify.zig:6-10,28-30`; `metal_attention_batch.zig:9-61` |
| QSA text prefill | `prompt_order`, all M | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16** | Same RC13 prefill path as native TensorFold; `nax_tile` bf16 tensor-unit matmul; 3 bf16 probability parts. `metal_attention.zig:510-524,525-552`; `metal_attention_prefill.zig:7-8`; `kernels/metal/qwen4/attn_tile.metal:5-198`; `attn_prefill.metal:19-134` |
| QSA vision prefill | `prompt_order=false` | **PRECISION-MATCHED / LOSSLESS** | exact vector/verify path. `metal_gpu.zig:865`; `metal_attention.zig:525-560` |
| Indexer | blocks≥512 | **PRECISION-MATCHED** | fp16 screening + exact fp32 rescore; certified selection. `metal_attention.zig:430-460`; `metal_attention_index.zig:6-8`; `kernels/metal/qwen4/idx_prefill.metal:14-69,86-108,154-585` |
| Router | decode/verify/vision | **PRECISION-MATCHED / LOSSLESS** | fp16 router, f32 logits, bf16-rounded select for HF parity. `metal_units.zig:408-460`; `kernels/metal/qwen4/exl3_units_moe.metal:44,91,124-125` |
| Router text prefill | `prompt_order`, int8 MoE | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16** | Same RC13 prefill path as native TensorFold; `f16_nax` split/direct inside int8 MoE path. `metal_int8_moe.zig:274-280`; `metal_f16_nax.zig:57-84` |
| Experts decode/verify/vision | units/Prefill | **PRECISION-MATCHED / LOSSLESS** | EXL3 fp16 decode, f32 accum, half activation, f32/bf16 combine. `metal_units.zig:398-560`; `metal_prefill.zig:214-325`; `kernels/metal/qwen4/exl3_units_moe.metal:205-231,274-303` |
| Experts text prefill | `prompt_order`, all M | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16** | Same RC13 prefill path as native TensorFold; int8 W8/A8 requant, `q4im_mul1` 42.84 dB SNR, int8 SwiGLU. `metal_gpu.zig:512-516`; `metal_int8_moe.zig:250-264`; `kernels/metal/qwen4/int8_moe.metal:33-49,179-205,242-277`; `int8_moe_glue.metal:204-260,293-339,410-436` |
| LM head greedy decode | head screen | **LOSSLESS** | Certified W4 screen + exact EXL3 verify. `tools/chat/qwen4-35b/recipe/src/qwen4_subframe_core.zig:1292-1300`; `metal_head_screen.zig:1-7,232-379`; `kernels/metal/qwen4/head_screen.metal:299-379,472-582` |
| LM head top-k/verify/prefill | all M | **PRECISION-MATCHED / LOSSLESS** | EXL3 8-bit; int8 dense fails `w_bytes` for head. `metal_gpu.zig:371-394`; `metal_prefill.zig:108-199`; `metal_int8_dense.zig:101` |
| PLE | all regimes | **PRECISION-MATCHED / LOSSLESS** | BF16/f32 gate/conv; `f16_nax` direct bf16 for bf16 input. `metal_ple.zig:239-308`; `metal_gpu.zig:919-996`; `kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal:190-246`; `q4_ple_conv_f30f7bbf4be76b4e.metal:186-195` |
| Vision tower | all regimes | **PRECISION-MATCHED / LOSSLESS** | BF16 weights/activations, f32 sums, BF16 output. `engine/zig/src/core/qwen_vl/tower.zig:300-340`; `weights.zig:147`; `core.zig:1657-1685` |
| DFlash2 drafter | bits=4, chain | **PRECISION-MATCHED to native TensorFold; CHECKPOINT-LOSSY vs BF16 drafter** | Same `prepared_q4_reference` as native TensorFold; Q4 prepared linears + 4-bit draft head; target verification exact. `core.zig:1400-1407`; `engine/zig/src/native/qwen4_dflash2.zig:73-78,142-175`; `engine/zig/src/families/qwen27/dflash/runtime_backend.zig:126-168` |
| DFlash2 taps | all draft rows | **PRECISION-MATCHED** | BF16 tap contract; f32→BF16 rounding. `metal_taps.zig:1-4,20-30` |
| Verify/commit/rollback | verify replay | **LOSSLESS / PRECISION-MATCHED** | exact state bytes; `abort`/snapshot restore exact. `core.zig:817-864`; `state.zig:278-341`; `snapshot.zig:95-135` |
| KV/recurrent state | all | **LOSSLESS** | conv/PLE/KV/index/pooled bf16; recurrent f32; history u32; logits f32. `state_layout.zig:40-52`; `config.zig:6-7` |
| Top-k/LSE | `return_topk` | **PRECISION-MATCHED** | f32 retained; merge order differs (~5.97e-10 KL vs previous core). `core.zig:157-200,934-979` |
| MTP | unreachable | **N/A** | `options.mtp=false`; checkpoint MTP tensors unloaded. `core.zig:505`; `engine.zig:60`; `model.zig:36,61-79` |

### 2.2 Silent downgrade audit

**No SubFrame-only precision downgrade found.** The candidate core wraps the native TensorFold RC13 engine; the text-prefill prompt-order paths (HC32 NAX/int8, GDN fp16 scan, QSA `nax_tile` bf16, router `f16_nax` inside int8 MoE, experts int8 W8/A8) are the native TensorFold RC13 prefill path itself. The candidate prefill KL vs native RC13 prefill is 2.219e-9 with top-1 100% and zero missing support, confirming the candidate is **PRECISION-MATCHED to native TensorFold** on those paths. Relative to the BF16 checkpoint they are **CHECKPOINT-LOSSY** (shared with native TensorFold), not SubFrame-only downgrades. Decode, verify, vision prefill, PLE, vision tower, head-screen greedy decode, and state commit/rollback are precision-matched or lossless relative to the native RC13 exact path. The DFlash2 drafter uses the same `prepared_q4_reference` as native TensorFold (PRECISION-MATCHED to native; CHECKPOINT-LOSSY relative to the BF16 drafter checkpoint); target verification is exact. MTP is unreachable (`options.mtp=false`).

---

## 3. Inkling-2-Mini

Checkpoint: NVFP4 experts layers 0–19 and MXFP8 experts layers 20–23; BF16 dense/norms/attention/vision/drafter. No dispatch-level silent downgrade found.

### 3.1 Checkpoint and loader

| Area | Regime | Stored → loaded → compute | Verdict | Notes / refs |
| --- | --- | --- | --- | --- |
| Checkpoint experts | layers 0–19 NVFP4; 20–23 MXFP8 | U8/F8_E4M3 codes + scales; dequantized on the fly to BF16 | **CHECKPOINT-LOSSY** (separate) | `engine/zig/src/families/inkling2/metal/model.zig:111-127` |
| Checkpoint dense/norms/attention/vision/drafter | all | BF16 (F32 queries for AR/loop) | **LOSSLESS** | `model.zig:129-192` |
| Loader | all | raw BF16/F32 bytes; no dequant/requant on load | **LOSSLESS** | `model.zig:129-192`; `core.zig:1190-1216` |

### 3.2 Per-layer / per-dispatch matrix (condensed)

| Area / op | Guard / regime | Stored → loaded → compute | Activation | Accum / output | Scale / rounding | KV / state | Source refs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Embedding + embed_norm | all rows | BF16 → BF16 → BF16 | BF16 table | FP32 sum → BF16 | eps 1e-6 | — | `engine/zig/src/families/inkling2/metal/glue.zig:97-103`; `kernels/metal/inkling2/glue.metal:47-68`; `model.zig:137-140` | **LOSSLESS** |
| Pre-attn RMSNorm / AR | all rows | BF16 norm → BF16 → BF16 | BF16 blocks + FP32 partial | FP32 dots/softmax → FP32 out | eps 1e-6 | — | `forward.zig:169-200`; `glue.zig:109-156`; `glue.metal:155-315` | **LOSSLESS** |
| Attention-residual queries | all rows | F32 queries → F32 → F32 | BF16 blocks + FP32 partial | FP32 dots/softmax → FP32 out | FP32 | — | `model.zig:137-149`; `glue.zig:109-115`; `glue.metal:155-184` | **LOSSLESS** |
| Block inv_rms / partial runtime | all rows | — | BF16 blocks / BF16 p/x | FP32 inv_rms / FP32 t; BF16 p out | `bfloat(t+x)` | — | `glue.zig:118-126`; `glue.metal:186-200`; `runtime.metal:18-28`; `runtime_plan.zig:97-104` | **LOSSLESS** |
| Dense projections (attn q/k/v/r/gate/sink/o) | all rows; `rows<=32` sp_matvec; `rows>=16` dense_mma if `!tensorUnits` | BF16 → BF16 → BF16 | BF16 | FP32 accum → BF16 | one BF16 store | — | `model.zig:155-178`; `forward.zig:115-152`; `dense.zig:12,42-54`; `dense_mma.metal:13-80` | **LOSSLESS** |
| Global dynamic conv projection | all rows | BF16 static_w + projection → BF16 → BF16 | BF16 input/taps | FP32 accum → BF16 | `bfloat(sum/3)` | BF16 conv state | `model.zig:129-135`; `forward.zig:253-272`; `glue.zig:167-175`; `glue.metal:331-351` | **LOSSLESS** |
| Loop controllers (layers 6–17) | rows=1 scalar; 2–7 split; ≥8 MMA | BF16 down/forget/gain → BF16 → BF16 | FP32 h/m | FP32 accum → BF16 zeta → FP32 blend | four FP32 blend steps | FP32 messages | `model.zig:183-192`; `forward.zig:73-83`; `loop.zig:80-116`; `loop.metal:96-177`; `loop_split.metal:6-70`; `loop_mma.metal:8-94` | **LOSSLESS** |
| Router weight | rows=1 single; rows>=2 split | BF16 `[128,2304]` → BF16 → BF16; bias F32 | BF16 x | FP32 scores/sigmoid → FP32 weights | FP32; `route_scale=8` | — | `model.zig:178-179`; `glue.zig:177-197`; `glue.metal:354-411`; `glue_split.metal:4-37` | **PRECISION-MATCHED** |
| MLP norms | all rows | BF16 → BF16 → BF16 | BF16 blocks + FP32 partial | FP32 stats → BF16 | eps 1e-6 | — | `model.zig:174-175`; `glue.zig:148-156`; `glue.metal:277-315` | **LOSSLESS** |
| Attention prep (q/k/v/rel) | all rows | BF16 → BF16 → BF16 | BF16 | FP32 clip/scale → BF16 | qk_clip 22.6274, rel_clip 8 | BF16 write | `attention.zig:95-99`; `attention.metal:33-98`; `forward.zig:253-272` | **LOSSLESS** |
| Sliding/decode attention | `l.window > 0` | BF16 q/k/v/rel → BF16 → BF16 | BF16 | FP32 dot/softmax, BF16 P, FP32 accum → BF16 | `scale=1/sqrt(128)`, `LOG2E`, BF16 P | BF16 read | `attention_plan.zig:85-93`; `attention.zig:103-121`; `attention.metal:102-215` | **LOSSLESS** |
| Global/prompt attention | `l.window == 0`; `usePrompt` | BF16 q/k/v/rel → BF16 → BF16 | BF16 | `tfp::frag<float>` accum, BF16 P → BF16 out | BF16 P, FP32 exp2 | BF16 read | `attention_plan.zig:71-73,85-93`; `attention.zig:17-79,103-121`; `prompt_attention.metal:37-163` | **LOSSLESS** |
| Tree attention | global prompt tree; sliding decode tree | BF16 | BF16 | FP32 partials → BF16 out | same | BF16 read | `attention_plan.zig:106-137`; `attention.zig:123-152`; `prompt_attention.metal:181-313` | **LOSSLESS** |
| Attention merge | all rows | — | FP32 part_o/part_ml, BF16 sink/gate | FP32 merge → BF16 out | `exp2`, sigmoid gate | — | `attention.metal:180-215` | **LOSSLESS** |
| NVFP4 experts (layers 0–19) | rows=1 scalar; 2–15 grouped; ≥16 MMA | U8 codes + F8_E4M3 scales + F32 amax/denom → raw → BF16 on the fly | BF16 | FP32 accum → BF16 | `phi=bf16(amax)/bf16(denom)`; `bf16(e2m1*e4m3*phi)` | — | `model.zig:111-127`; `forward.zig:283-323`; `experts.zig:139-170,220-287`; `experts.metal:25-44,69-86,138-206`; `experts_mma.metal:72-99,130-217`; `experts_grouped.metal:46-101,207-274` | **PRECISION-MATCHED** (checkpoint NVFP4 lossy, separate) |
| MXFP8 experts (layers 20–23) | rows=1 scalar; 2–15 grouped; ≥16 MMA | F8_E4M3 + U8 scales → raw → BF16 on the fly | BF16 | FP32 accum → BF16 | `bf16(e4m3*2^(ue8m0-127))` | — | `model.zig:111-127`; `forward.zig:283-323`; `experts.zig:148-170,220-287`; `experts.metal:40-44,121-124,159-206`; `experts_mma.metal`; `experts_grouped.metal` | **PRECISION-MATCHED** (checkpoint MXFP8 lossy, separate) |
| Expert combine / group | all rows / rows>=2 | — | BF16 down / u32 | FP32 accum → BF16 / integer | ascending expert index; FP32 route weights | — | `experts.zig:188-196,206-218,248-255`; `experts.metal:234-...`; `experts_mma.metal:18-31` | **PRECISION-MATCHED / LOSSLESS** |
| Cross-pass messages | all rows | F32 queries → F32 → F32 | BF16 banks | FP32 dots/softmax → FP32 out | `1/48` scale | FP32 messages | `loop.zig:71-78`; `loop.metal:26-94`; `loop_plan.zig:98-125` | **LOSSLESS** |
| Loop gates | rows=1 scalar; 2–7 split; ≥8 MMA | BF16 down/forget/gain → BF16 → BF16 | FP32 h/m | FP32 accum → BF16 zeta → FP32 blend | four FP32 blend steps | FP32 messages | `forward.zig:76-83`; `loop.zig:80-116`; `loop.metal:96-177`; `loop_split.metal:6-70`; `loop_mma.metal:8-94` | **LOSSLESS** |
| LM head logits | rows≤4 r4; ≤8 r8; ≤16 r16; >16 r32 | BF16 unembed → BF16 → BF16 | BF16 h | FP32 serial dot → BF16 round → softcap30 FP32 | `ink_cap(bfloat(dot),30)` | — | `glue.zig:210-232`; `glue.metal:438-543` | **LOSSLESS** |
| Final norm + output_query AR | all rows | F32 output_query → F32 → F32 | BF16 blocks + FP32 partial | FP32 AR → BF16 p | FP32 | — | `forward.zig:380-388`; `glue.zig:148-156`; `glue.metal:277-315` | **LOSSLESS** |
| Static/dynamic conv | all rows | BF16 weights → BF16 → BF16 | BF16 taps | FP32 accum → BF16 | `sum/sqrt(5)` / `sum/3` | BF16 conv state | `model.zig:129-135`; `forward.zig:201-211,253-272`; `glue.zig:158-175`; `glue.metal:318-351` | **LOSSLESS** |
| Tree conv | tree verify | BF16 | BF16 | FP32 accum → BF16 | same | BF16 conv state | `tree.zig:48-62`; `tree.metal:20-57` | **LOSSLESS** |
| Conv/KV state storage | all | — | — | BF16 | — | **BF16** | `state.zig:35,46-49,67-69,125-131` | **LOSSLESS** |
| Snapshot / commit / rollback / tree keep | verify commit/rollback | — | raw BF16 KV/conv | raw copy | — | BF16 | `snapshot.zig:7-10,56-70`; `state.zig:222-250,300-308`; `core.zig:536-552,583-628`; `tree.zig:64-78`; `tree.metal:59-...` | **LOSSLESS** |
| DFlash2 drafter load | drafter_dir | all BF16 → BF16 → BF16 | BF16 | — | — | — | `dflash2_weights.zig:171-246`; `core.zig:1190-1216` | **LOSSLESS** |
| DFlash2 absorb / encode / topk / hold / propose | prefill/decode/commit; block 8; depth≤7 | BF16 weights → BF16 → BF16 | BF16/FP32 residual | FP32 accum → BF16; FP32 attention partials; FP32 selector | softcap30; eps 1e-6; RoPE theta 10000 | BF16 KV ring | `dflash2.zig:306-420`; `dflash2_kernels.zig:109-206`; `dflash2.metal:28-295,324-...` | **PRECISION-MATCHED** |
| DFlash2 clone / commit / rollback | draft_clone_slot / slot_commit_batch / slot_rollback | — | raw BF16 KV | raw copy | — | BF16 | `core.zig:583-628,1233-1253`; `dflash2.zig:232-256` | **LOSSLESS** |
| Vision tower | all | BF16 weights → BF16 → BF16 | BF16/FP32 | FP32 accum → BF16 | BF16 position sum; eps 1e-5; BF16 gelu | — | `vision.zig:323-400`; `vision_image.zig:23-26,50-...`; `vision_gemm.zig:40-105`; `vision.metal`; `vision_gemm.metal:117-139` | **LOSSLESS** |

### 3.3 Silent downgrade audit

**No silent precision downgrade found.** All M-threshold paths (M=2–7 split, M≥8 MMA, M≥16 MMA, M≥65–256 prefill chunks, batched decode, verify replay total≤64/>64) preserve BF16 weights/activations and FP32 accumulation. Contract tests are bit-exact or same-regime tolerance. The only lossy step is the checkpoint's NVFP4/MXFP8 expert quantization, marked separately. The recorded `kl-{decode,verify16,prefill}.json` receipts in `tools/chat/inkling2-mini/subframe/receipts/` are self-reference only and are **not** native-engine parity evidence.

---

## 4. KnowLine-4B

Checkpoint: plain HuggingFace safetensors, BF16 weights (F32 for `linear_attn.A_log` and `linear_attn.norm.weight`), no quantization, tied LM head. Reference: MLX bf16 (`serve_mlx.py` + mlx_lm Qwen3.5).

### 4.1 Checkpoint and loader

| Area | Regime | Stored → loaded → compute | Verdict | Notes / refs |
| --- | --- | --- | --- | --- |
| Checkpoint | all | BF16 weights; F32 A_log and GDN norm.weight; no scales/group | **LOSSLESS** | `checkpoint/config.json`; safetensors headers |
| Loader | all | raw byte copy into Metal shared buffers; no conversion | **LOSSLESS** | `tools/decide/knowline/macos/subframe/src/safetensors.zig:121-206`; `model.zig:65-133` |
| Repacking | all | zero-pad `in_proj_a/b` 32→64 rows only | **LOSSLESS** | `model.zig:80-90,118-119` |

### 4.2 Per-layer / per-dispatch matrix

| Layer / op | Guard / regime | Stored → loaded → compute | Activation | Accum / output | Scale / rounding | KV / state | Source refs | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Embedding lookup | all | BF16 → BF16 → BF16 | ids u32 | BF16 out | none | — | `forward.zig:498`; `knowline.metal:108-121` | **PRECISION-MATCHED** |
| RMSNorm / rmsnorm_add | all | BF16 gain, `1+w` in F32 | BF16 | F32 reduce, BF16 out | `rsqrt(mean+1e-6)` F32 | — | `forward.zig:499,555,562,564`; `knowline.metal:127-193` | **PRECISION-MATCHED** |
| GDN in_proj qkv/z/a/b | all | BF16 → BF16 → BF16 | BF16 | F32 tensor-op accum, BF16 out | — | — | `forward.zig:506-509`; `knowline.metal:11-40` | **PRECISION-MATCHED** |
| GDN conv_silu / conv_update | all | BF16 conv weight | BF16 qkv + BF16 conv state | F32 conv accum; conv bf16; sigmoid bf16; out bf16 | extra BF16 rounding of conv/sigmoid | conv state BF16 | `forward.zig:511-512`; `knowline.metal:201-252` | **PRECISION-MATCHED** |
| GDN split_norm / v_copy / gate | all | A_log F32, dt_bias BF16 | BF16 | F32 norm; `qn=bf16(sq*bf16(q*inv))`; `g=exp(-exp(A_log)*sp)` F32; beta BF16 | `sq=1/128`, `sk=1/sqrt(128)`, eps `1e-6/128` | — | `forward.zig:513-515`; `knowline.metal:256-324` | **PRECISION-MATCHED** |
| GDN chain recurrence | all (sequential) | — | q/k/v BF16→F32; g F32; beta F32 | **state F32**, F32 accum, y BF16 | `simd_sum` over 4 elems/lane then 32 lanes | **GDN state F32** | `forward.zig:517,117`; `knowline.metal:329-372` | **PRECISION-MATCHED** |
| GDN norm_gate | all | GDN norm.weight **F32** | y BF16, z BF16 | `normed=bf16(y*inv)`; silu F32; out bf16 | F32 weight, F32 silu | — | `forward.zig:518`; `knowline.metal:376-401`; `model.zig:122` | **PRECISION-MATCHED** |
| GDN out_proj | all | BF16 → BF16 → BF16 | BF16 | F32 accum, BF16 out | — | — | `forward.zig:519` | **PRECISION-MATCHED** |
| Attention q/k/v projections | full-attn layers | BF16 → BF16 → BF16 | BF16 | F32 accum, BF16 out | — | — | `forward.zig:523-525` | **PRECISION-MATCHED** |
| attn_prep_q / attn_prep_kv | full-attn layers | BF16 q/k/v norms, `1+w` F32 | BF16 | F32 norm; KV written BF16 | cos/sin F32→BF16; scale 1/16 | **KV BF16** | `forward.zig:526-529,113`; `knowline.metal:408-511` | **PRECISION-MATCHED** |
| Attention decode | `rows <= 8` | — | q BF16, KV BF16 | F32 dot; online softmax F32; PV F32; out BF16 | scale 1/16 | KV BF16 | `forward.zig:530-531`; `knowline.metal:623-668` | **PRECISION-MATCHED** |
| Attention prefill | `rows > 8` | — | A/G BF16, KV BF16 | scores F32; **P written F32**; PV float×bfloat tensor-op MMA, accum F32; attn F32; out BF16 | scale 1/16; softmax F32 kept F32 | KV BF16 | `forward.zig:536-548`; `knowline.metal:547-594,599-619,74-106` | **PRECISION-MATCHED** (matches MLX SDPA and decode `rows <= 8`) |
| Attention o_proj | full-attn layers | BF16 → BF16 → BF16 | BF16 | F32 accum, BF16 out | — | — | `forward.zig:551` | **PRECISION-MATCHED** |
| MLP gate/up/down | all layers | BF16 → BF16 → BF16 | BF16 | F32 accum, BF16 out | — | — | `forward.zig:556-559` | **PRECISION-MATCHED** |
| MLP silu_mul | all layers | — | gate/up BF16 | F32 silu; out BF16 | F32 | — | `forward.zig:558`; `knowline.metal:673-684` | **PRECISION-MATCHED** |
| Final RMSNorm | all | BF16 gain, `1+w` F32 | BF16 | F32 norm, BF16 out | F32 | — | `forward.zig:564`; `knowline.metal:161-193` | **PRECISION-MATCHED** |
| LM head (tied) | all (`need_logits`) | BF16 embed → BF16 → BF16 | BF16 | F32 tensor-op accum, BF16 logits | — | — | `forward.zig:574-575,604-605`; `model.zig:100` | **PRECISION-MATCHED** |
| Label logits / log-softmax | all | — | BF16 logits→F32 | lse computed in **F64** over BF16 logits, cast F32; `out=bf16ToF32(logit)-lse` | F64 sum (more precise than MLX F32) | — | `forward.zig:365-384`; `core.zig:616-630`; `serve_systemone.py:score` | **PRECISION-MATCHED** |
| KV cache / conv ring / GDN state | all | — | — | BF16 read/write; conv BF16; GDN F32 | — | **KV BF16, conv BF16, GDN F32** | `forward.zig:113,115,117,230-234,527-531,543-546`; `knowline.metal:225-252,347,372` | **PRECISION-MATCHED** |
| Verify/commit/rollback | `SF_STEP_VERIFY_REPLAY` / `slotCommitBatch` / `slotRollback` | same `runChunk`; backup/snapshot copies | same | same | — | same | `core.zig:315-353,537-556`; `forward.zig:285-353` | **PRECISION-MATCHED** (partial-accept replay attention path depends on `a<=8` vs `a>8`) |
| MTP / DFlash2 / vision | — | `draft_*=null`, `max_draft_width=0`; `vision_encode=null` | not loaded | — | — | — | `core.zig:221-222,673-682`; `safetensors.zig:142` | **N/A** |

### 4.3 Silent downgrade audit

**No silent precision downgrade after the Round 2 fix.** Attention **prefill** for `rows > 8` (M ≥ 9) now keeps softmax probabilities `P` in F32 before PV: `attn_softmax` writes `device float* P` (`knowline.metal:547-594`), `gemm_nn_f32` reads `device float* A` with `device bfloat* B` (`knowline.metal:74-106`), and `attn_P` is allocated at 4 bytes/element (`forward.zig:175`). This matches MLX SDPA (F32 softmax/PV) and the core's decode path (`rows <= 8`, `attn_decode` at `knowline.metal:623-668`). The previous BF16 `P` path was removed; the rebuilt core dylib SHA-256 is `bacd38549204235a19de58f4c40f98b9e3e2b2eb4a3168161e5ea15d8822904e`. Minor extra BF16 rounding of sigmoid in `conv_silu`, RoPE cos/sin, and `gdn_split_norm` is not a storage downgrade. Label-logit `lse` in F64 and `silu_mul` in F32 are more precise than the reference, not lossy.

---

## 5. Muse-Glimmer-1.5-30B-NVFP4 (R8A)

Merged from `feat/subframe-mac-muse-glimmer-30b` (HEAD `52051257846dcdec715f68f2fe6e934c35ed47ff`). Frozen receipts:
`tools/chat/muse-glimmer-30b/receipts/precision-matrix.json` (SHA-256 `0e505321aa07425166d044f14f332ba0afbc2332a6b8ea8c2fb147123c4fee0d`),
`kl-independent-regimes.json` (SHA-256 `6b542f045014d37d2f4971ed32ab85590d2932acdacdbac4690e6a324cc0bec2`),
and `README.md` (SHA-256 `d02a20b931ee8bb55fa4a773ddc591f0d22d90f06964d85a225c700b64935816`).
Core binary SHA-256 `856bac6e77361dbe579a1856af3e70ea231b5d7e7072d9b2d845abda66eaac53`; artifact commit `dfb3c47ea50f46a5e4733018971bef1f2ef8cbbe`.

| Area | Regime | Stored → loaded → compute | Activation | Accum / output | KV / state | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Checkpoint | all | ModelOpt NVFP4: E2M1 codes (uint8, 2 values/byte), E4M3 group-16 scales, FP32 global scale2; Apache-2.0, revision `10be8b0abc62ea899ac715f7d9ad29517b203604` | — | — | — | **CHECKPOINT-LOSSY** vs BF16 (separate) |
| Decode M=1 | `mg_gemv_nvfp4_lut` | codes/scales + scale2 → on-the-fly FP32 dequant in registers | BF16 activation | FP32 FMA accumulation, BF16 output | KV BF16 | **PRECISION-MATCHED** |
| Batched decode M=2..16 | `mg_gemm_skinny` (N≥16384) / GEMV LUT otherwise | codes/scales + scale2 → on-the-fly BF16 dequant (shared tile or `w_bf16` scratch) | BF16 | BF16×BF16 tensor-core MMA, FP32 accumulation, BF16 output | KV BF16 | **PRECISION-MATCHED** |
| Prefill M>16 | dequant + `mg_gemm_bf16_hl` / MPP `matmul2d` BF16 | codes/scales + scale2 → on-the-fly BF16 dequant | BF16 | BF16×BF16 MMA, FP32 accumulation, BF16 output | KV BF16 | **PRECISION-MATCHED** |
| Attention QK/PV | all | BF16 operands | BF16 | BF16×BF16 tensor-core MMA, FP32 accumulation, BF16 output | KV BF16 | **PRECISION-MATCHED** (earlier FP16 PV path removed) |
| Norms / embedding / LM head / softcap | all | FP32 norm weights (1+w centered; w*output_multiplier final) on BF16 activations; NVFP4 embedding/head dequant on the fly | BF16 | FP32 accumulation, BF16 output; FP32 softcap → BF16 | — | **PRECISION-MATCHED** |
| Fallback `mg_gemm_nvfp4` | not exercised | — | — | — | — | **N/A** (unreachable because `w_bf16` scratch is sized to the max projection; precision-matched by construction) |
| DFlash-2 assistant | fetched/pinned, not wired | — | — | — | — | **N/A** (current core runs plain decode; no drafter/MTP) |

**Verdict:** PRECISION-MATCHED for all dispatch paths, **0 LOSSY paths**; no FP8/FP16/INT8/FP4 activation or KV downgrade, no `simdgroup_matrix` path, no tuning `getenv()` variables. The 52-layer matrix is in `precision-matrix.json`; the independent MLX reference receipt is in `kl-independent-regimes.json`.

---

## 6. Cross-core verdict summary

| Core | Checkpoint | Loader | Dispatch verdict | Silent downgrade flags |
| --- | --- | --- | --- | --- |
| qwen3.8-27b | CHECKPOINT-LOSSY (q4/g64); drafter BF16→q4/g64 load lossy | LOSSLESS repack | PRECISION-MATCHED/LOSSLESS across reachable regimes | None reachable; vision not wired; ANE off; MTP reachable and precision-matched |
| qwen4-35b-a3b | CHECKPOINT-LOSSY (EXL3 4.08 bpw) | LOSSLESS | Decode/verify/vision/PLE/head-screen/state LOSSLESS or PRECISION-MATCHED; text-prefill paths PRECISION-MATCHED to native TensorFold | **No SubFrame-only downgrade**; text-prefill paths (HC32 NAX/int8, GDN fp16 scan, QSA `nax_tile` bf16, router `f16_nax`, experts int8 W8/A8) and DFlash2 drafter are CHECKPOINT-LOSSY vs BF16 (shared with native TensorFold); MTP unreachable |
| Inkling-2-Mini | CHECKPOINT-LOSSY (NVFP4 layers 0–19, MXFP8 layers 20–23) | LOSSLESS | PRECISION-MATCHED/LOSSLESS across reachable regimes | None dispatch-level; self-reference KL receipts are not native parity |
| KnowLine-4B | LOSSLESS (BF16) | LOSSLESS | PRECISION-MATCHED all paths | **0 LOSSY**; attention prefill `rows > 8` now keeps P F32 (rebuilt core `bacd3854…`); decode `rows <= 8` keeps P F32 |
| Muse-Glimmer-1.5-30B-NVFP4 | CHECKPOINT-LOSSY (ModelOpt NVFP4) | LOSSLESS | PRECISION-MATCHED all paths | **0 LOSSY**; fallback not exercised; DFlash-2 assistant not wired |

## 7. Gate flags

- **qwen4-35b-a3b:** no SubFrame-only downgrade found. The text-prefill prompt-order paths are the native TensorFold RC13 prefill path (candidate prefill KL vs native RC13 prefill 2.219e-9, top-1 100%, zero missing support), so they are **PRECISION-MATCHED to native TensorFold** and **CHECKPOINT-LOSSY relative to the BF16 checkpoint** (shared with native TensorFold). The DFlash2 drafter is likewise native-identical (`prepared_q4_reference`) and CHECKPOINT-LOSSY vs the BF16 drafter checkpoint; MTP is unreachable.
- **KnowLine-4B:** attention prefill now keeps P F32 before PV (`rows > 8`), matching MLX SDPA and decode; **0 LOSSY** dispatch paths after the Round 2 fix.
- **qwen3.8-27b:** no silent dispatch downgrade; checkpoint and drafter load losses are separate.
- **Inkling-2-Mini:** no silent dispatch downgrade; checkpoint expert quantization is separate; self-reference KL receipts are not accepted as independent parity evidence.
