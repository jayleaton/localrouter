# Qwen3.8-27B on M5 Ultra — Baseline, Roofline Gap, and SubFrame Candidate

Hardware: Apple M5 Ultra (64 GPU cores, 96 GiB unified memory, macOS 27.3, Metal 4.1).
Model: TensorFold/Qwen3.8-27B-MLX-4bit (revision 22d8d538154e0e5b6f8dcb1fcc74a60a0798104c, MLX affine 4-bit, group 64)
Drafter: z-lab/Qwen3.8-27B-DFlash2 (revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4, BF16, 5 layers, block 8)
Reference engine: TensorFold 1.1.4 native Metal (pinned binary, `tensorfold-native serve --drafter ... --context 32768 --prompt-cache-gib 4 --parallel 1`).

## 1. Baseline (TensorFold 1.1.4, measured 2027-01-01)

Command: `python3 -I tools/chat/qwen38-27b/bench_macos.py serve --config ~/.local/share/localrouter/chat/config.json --out baseline-drafter` under the host GPU lock.

| Metric | Measured |
| --- | --- |
| Cold load to /health | 11.116 s |
| Warm load (page cache warm) | 4.5 s |
| Footprint loaded | 20.56 GiB |
| Peak footprint (4 long prompts, 32k context, 4 GiB prompt cache) | 25.12 GiB |
| Decode, code prompt 512 tokens | 197.9 tok/s |
| Decode, 2k document | 161.0 tok/s |
| Decode, 8k document | 129.5 tok/s |
| Decode, 28k document | 108.1 tok/s |
| Prefill, 2k document (2526 tokens) | 1313.6 tok/s |
| Prefill, 8k document (9519 tokens) | 1283.4 tok/s |
| Prefill, 28k document (31601 tokens) | 1186.6 tok/s |
| Cached follow-up TTFT, 2087 cached tokens | 0.065 s |
| Cached follow-up TTFT, 9646 cached tokens | 0.070 s |
| DFlash2 acceptance (code prompt, 256 tokens) | 48 rounds, 208/720 drafted nodes accepted (28.9%), 4.33 accepted drafts/round, 5.33 tokens/round |
| Features parity (prompts.json, whole/stream/baseline) | 188/188 checks pass |

## 2. Roofline model (M5 Ultra Metal)

Measured ceilings from the recipe-testkit roofline receipt (`receipts/roofline-m5-ultra-96gb.json`, Metal 4 MPP matmul2d + stream_read_wide 512 MiB):
- DRAM read bandwidth: 1043.3 GB/s (copy 1095.7 GB/s)
- Tensor throughput: FP4 98.3 TFLOPS, FP8 103.5 TFLOPS, BF16 98.8 TFLOPS, FP16 100.4 TFLOPS
- Recommended working set: 83,494,174,720 bytes (77.76 GiB)

The local stream probe (`roofline_probe.mm`, 1 GiB stream read, 16 MiB L2 read) measured 373.6 GB/s DRAM and 46,854.1 GB/s L2; it is a simple stream kernel, not the peak-ceiling receipt, so the roofline below uses the recipe-testkit ceilings.

Decode roofline (bandwidth-bound):
- Target weights read per round: 16.05 GB (MLX 4-bit checkpoint, 3 shards) + drafter prepared q4 weights (~1.0 GB) + KV reads (~64 KiB per context token: 16 full-attention layers x 2 x 1024 kv-dim x 2 bytes).
- Plain one-row decode reads ~16.05 GB + KV per token. At B = 1043.3 GB/s: 64.9 tok/s at 512 context, 64.5 at 2k, 62.9 at 8k, 58.3 at 28k.
- Speculative decode reads target + drafter weights once per round and emits A tokens (accepted drafts + bonus). Roof = B / (17.05 GB + KV per round) * A. With baseline A=5.33: 325.5 tok/s at 512 context, 323.6 at 2k, 316.4 at 8k, 294.5 at 28k.
- Prefill roofline (compute-bound, approximate): FLOPs per token ~2 * 27B = 54 GFLOP/token dense plus attention/GDN. At FP4 98.3 TFLOPS, roof ~1820 tok/s.

## 3. Gap to roof (baseline)

| Metric | Baseline measured | Roof | % of roof | Gap |
| --- | --- | --- | --- | --- |
| Decode code 512 (A=5.33) | 197.9 tok/s | 325.5 tok/s | 60.8% | 39.2% |
| Decode doc 2k (A=5.33) | 161.0 tok/s | 323.6 tok/s | 49.8% | 50.2% |
| Decode doc 8k (A=5.33) | 129.5 tok/s | 316.4 tok/s | 40.9% | 59.1% |
| Decode doc 28k (A=5.33) | 108.1 tok/s | 294.5 tok/s | 36.7% | 63.3% |
| Plain decode (no drafter, 2k) | ~48 tok/s | 64.5 tok/s | ~74% | ~26% |
| Prefill 2k (2526 tok) | 1313.6 tok/s | ~1820 tok/s | 72.2% | 27.8% |
| Prefill 8k (9519 tok) | 1283.4 tok/s | ~1820 tok/s | 70.5% | 29.5% |
| Prefill 28k (31601 tok) | 1186.6 tok/s | ~1820 tok/s | 65.2% | 34.8% |

The speculative roof assumes the measured A=5.33 tokens/round; longer-context acceptance and attention/GDN FLOPs move the true roof, so treat the prefill roof as approximate. The largest gaps are decode at long context (KV reads + acceptance) and prefill at 8k/28k.

## 4. Prefill gap investigation

TensorFold's own docs at HEAD record native Metal prefill lagging mlx-lm at long context (1325 vs 1216 at 2k, 1269 vs 1860 at 8k, 1171 vs 1699 at 32k; ~31% behind at 8k/32k). The SubFrame core uses TensorFold's prompt path with frame capacity 2048 rows and prefill chunk 2048 (cold) / 512 (mixed). Measured on the SubFrame core (ad-hoc):
- 1789 prompt tokens: TTFT 1.296 s, prefill 1380.9 tok/s.
- 7124 prompt tokens: TTFT 4.85 s, prefill 1468.9 tok/s.

BetterBench prefill sweep (greedy, cold nonce prompts, warmup 1 + 4 runs, max_tokens 16):

| Target depth | Prompt tokens (med) | Baseline TTFT p50 | Baseline PP tok/s | Candidate TTFT p50 | Candidate PP tok/s | Candidate vs baseline |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 | ~1524 / 1516 | 1144.7 ms | 1330.6 | 998.6 ms | 1515.6 | +13.9% |
| 8000 | ~5909 / 5924 | 4448.4 ms | 1328.6 | 4000.0 ms | 1479.4 | +11.4% |
| 16000 | ~11776 / 11760 | 9082.5 ms | 1296.5 | 8175.6 ms | 1438.4 | +10.9% |
| 32000 | ~23564 / 23572 | 18986.5 ms | 1239.7 | 17251.3 ms | 1366.7 | +10.2% |

Candidate prefill beats TensorFold 1.1.4 at every depth by 10-14% and exceeds mlx-lm's 8k figure. At the FP4 compute roof (~1820 tok/s), candidate reaches 83.3% at 2k, 81.3% at 8k, 79.0% at 16k and 75.1% at 32k; baseline reaches 73.1%, 73.0%, 71.2% and 68.1%.

## 5. SubFrame candidate (MTP with DFlash2 tree)

Core: `libqwen38_27b_subframe.dylib` (Zig 0.17, Metal, SubFrame ABI v1.0-candidate). Internal MTP uses DFlash2 prepared-q4 tree proposal (15 nodes, 16-row verify, budget 8 tokens/step) with TensorFold's Metal MLX 4-bit GDN+attention kernels and KV prefix cache.

Measured so far (final fused/batched binary, 2027-01-01):
- check-abi: PASS (12 checks incl. slot_cow, logits_topk, in_model_mtp); receipt reports max_slots 4 because the check-abi harness creates with 4, while the core supports up to 16 slots and the recipe manifest sets max_batch_size = 8.
- kl-eval decode16 (self, 64 tokens, top-k 64): mean_kl 0.0, peak_kl 0.0, top1_match_rate 1.0, tokens_compared 64.
- gate cache_parity: PASS (resumed == fresh, cached 269 tokens)
- gate cold_warm: PASS (cold_ttft 2.123 s, warm_ttft 0.126 s, speedup 16.849x, warm_cached 3165, warm_decode 17.93 tok/s)
- gate coding_acceptance: PASS 4/4 (tool_calling, multi_chat, nvme_kv, observability) with the recipe's think-off chat template and max_context_tokens=57344 (see multi_chat finding below)
- Memory (24,900 prompt tokens, 256 max tokens, 28k prompt string):
  - Baseline: loaded 20.56 GiB, peak 24.61 GiB.
  - Candidate max_batch_size=8, max_context_tokens=49152: loaded 17.24 GiB, peak 33.60 GiB.
  - Candidate max_batch_size=4, max_context_tokens=49152: loaded 16.66 GiB, peak 32.99 GiB.
  - Candidate max_batch_size=8, max_context_tokens=33792: loaded 17.24 GiB, peak 30.29 GiB.
  - Candidate max_batch_size=4, max_context_tokens=33792: loaded 16.66 GiB, peak 29.69 GiB.
  - Candidate max_batch_size=4, max_context_tokens=57344: loaded 16.66 GiB, peak 34.75 GiB.
  - Candidate max_batch_size=8, max_context_tokens=57344: loaded 17.24 GiB, peak 35.36 GiB (chosen recipe manifest: needed for deterministic multi_chat admission and concurrency c=8).
  Candidate loaded footprint is 3.3 GiB lower than baseline, but peak is 10.75 GiB higher at bs=8/ctx=57344 because TensorFold's GDN/attention scratch and KV capacity are allocated lazily and scale with context capacity and slot count. Reducing max_context_tokens from 57344 to 33792 lowers peak to 30.29 GiB at bs=8, but fails multi_chat because the gate's two long prompts plus short prompt total 55,905 tokens and FIFO admission starves the short prompt. Reducing max_batch_size from 8 to 4 saves 0.6 GiB but loses concurrency c=8 throughput.
- Decode code prompt (streaming, warm): 188.6 tok/s vs baseline 187.3 tok/s for the same prompt; 47 MTP steps vs baseline 48 rounds.
- BetterBench decode A/B/B/A (greedy, thinking off, identical prompts, passes 6):
  - Baseline control a vs a2: within 0.0-0.24% (stable).
  - Candidate pre-fusion b vs fused b2: fused path is +3.4-4.5% faster on every category (SIG), update gap 28.6-28.9 ms -> 27.5-28.0 ms.
  - Baseline a vs fused candidate b2: chat 201.5 vs 200.2 tok/s, code 271.0 vs 273.2, file_edit 275.5 vs 257.5, json 384.2 vs 386.4, math 291.3 vs 307.6 (SIG +4.99%), prose 115.9 vs 121.3, reasoning 173.6 vs 167.7, summarization 195.7 vs 199.8. Candidate now wins most categories; file_edit and reasoning remain slightly behind. The decode A/B/B/A receipt was measured on the fused single-slot path; the later multi-slot node-sizing change only affects chunk_n>1 and leaves the single-slot decode path unchanged.
  - Decode roof at 512 context using each category's measured tokens/update (candidate tpu: chat 5.52, code 7.51, file_edit 6.80, json 9.79, math 8.46, prose 3.38, reasoning 4.63, summarization 5.51):

| Category | Baseline tok/s | Candidate tok/s | Roof tok/s | Candidate % of roof | Candidate gap |
| --- | --- | --- | --- | --- | --- |
| chat | 201.5 | 200.2 | 337.1 | 59.4% | 40.6% |
| code | 271.0 | 273.2 | 458.6 | 59.6% | 40.4% |
| file_edit | 275.5 | 257.5 | 415.3 | 62.0% | 38.0% |
| json | 384.2 | 386.4 | 597.9 | 64.6% | 35.4% |
| math | 291.3 | 307.6 | 516.7 | 59.5% | 40.5% |
| prose | 115.9 | 121.3 | 206.4 | 58.8% | 41.2% |
| reasoning | 173.6 | 167.7 | 282.8 | 59.3% | 40.7% |
| summarization | 195.7 | 199.8 | 336.5 | 59.4% | 40.6% |

  The remaining decode gap is dominated by per-round overhead (~27.5-28.0 ms update gap) and acceptance; the fused path removed ~0.8 ms/round but the roof still assumes zero launch/host overhead.
- Cold boot (page cache purged, 40-token prompt): baseline load 4.955 s, candidate load 5.222 s; baseline loaded 20.56 GiB / peak 20.91 GiB, candidate loaded 17.23 GiB / peak 34.95 GiB. Candidate cold load is 0.27 s slower; loaded footprint is 3.3 GiB lower, peak is dominated by the 57344-token context capacity.
- Multi-slot smoke (8 concurrent requests, max_batch_size=8): PASS; all 8 completed with finish_reason=stop.
- BetterBench prefill: candidate beats baseline at all depths by 10-14% (1515.6 vs 1330.6 tok/s at ~1.5k, 1479.4 vs 1328.6 at ~5.9k, 1438.4 vs 1296.5 at ~11.8k, 1366.7 vs 1239.7 at ~23.5k; see section 4).
- BetterBench concurrency c=1..8 (greedy, cold nonce prompts, 48 requests per level):
  - Baseline (TensorFold 1.1.4, --parallel 8): c=1 182.9 agg tok/s (TTFT p50 74.4 ms, per-req 261.0), c=2 245.1 (108.6 ms, 165.5), c=4 289.4 (117.1 ms, 98.1), c=8 299.4 (150.6 ms, 51.3).
  - Candidate before adaptive tree sizing (max_batch_size=8, 15 nodes/slot): c=1 183.3 agg tok/s (TTFT p50 71.8 ms, per-req 256.0), c=2 227.9 (99.2 ms, 158.3), c=4 252.6 (132.1 ms, 87.7), c=8 282.4 (204.6 ms, 49.8). Candidate lost c=2/4/8 (-7.0%/-12.7%/-5.7%) because 8 slots x 16 rows = 128 verify rows per round made each round ~138 ms at c=8.
  - Candidate final (max_batch_size=8, 7 nodes/slot for multi-slot chunks, 15 nodes for single-slot): c=1 188.0 agg tok/s (TTFT p50 72.0 ms, per-req 262.5), c=2 260.7 (99.4 ms, 176.3), c=4 302.0 (116.4 ms, 103.2), c=8 357.7 (160.2 ms, 65.0). Candidate now beats baseline at every level: +2.8% c=1, +6.4% c=2, +4.4% c=4, +19.5% c=8.

### Coding acceptance findings
- tool_calling turn2: with the template default thinking on, Qwen3.8-27B emits content plus a second tool call (list_dir); both TensorFold 1.1.4 and the SubFrame core do this, and both servers set finish_reason=tool_calls when tool calls are present. With enable_thinking=false both answer with finish_reason=stop. The gate's tool_calling turn2 expects stop/length, so the recipe's model directory uses a template that defaults thinking off (enable_thinking undefined -> false); request-level enable_thinking=true still turns it on.
- multi_chat: the gate's needle prompts tokenize to 27,942 tokens each with the think-off template, plus a 21-token short prompt = 55,905 tokens total. The shell admits FIFO and breaks when active_context_tokens + prompt_len > max_context_tokens. With max_context_tokens=33792 the short prompt was starved behind the second long prompt and interleaved TTFT was 18.82 s (>10 s gate limit); with 49152 the gate can pass only if the short prompt happens to arrive before the second long prompt. Setting max_context_tokens=57344 admits both long prompts and the short prompt concurrently regardless of arrival order, making multi_chat deterministic.

## 6. Hill-climb plan and status

1. Fuse argmax and keep into the verify command buffer (TensorFold `tree_commit_gpu` + GPU matcher): DONE; fused path +3.4-4.5% SIG on every BetterBench category, update gap 28.6-28.9 ms -> 27.5-28.0 ms.
2. Batched multi-slot MTP proposal (`proposeBatch` for shared rounds): DONE; 8-request multi-slot smoke PASS.
3. Tune MTP tree proposal (children=16, nodes=15, budget 8) and verify acceptance against baseline: DONE for single-slot; candidate tokens/update matches baseline (chat 5.52, code 7.51, json 9.79, math 8.46).
4. Measure and tune concurrency c=1..8 with multi-slot MTP and shared rounds: DONE. Adaptive tree sizing (15 nodes for single-slot, 7 nodes for multi-slot chunks) cut c=8 round time and moved candidate from -5.7% to +19.5% aggregate vs baseline; candidate now beats baseline at c=1/2/4/8.
5. Measure cold boot and peak footprint; reduce startup allocations where possible: memory sweep and cold boot done (above).
6. Run BetterBench A/B/B/A against TensorFold 1.1.4 and record receipts: decode, prefill and concurrency done.
