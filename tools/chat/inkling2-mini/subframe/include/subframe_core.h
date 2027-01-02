/*
 * subframe_core.h — SubFrame C11 Model Core ABI v1.0-candidate (0.x pre-freeze)
 *
 * Stability notice:
 *   - This header is a v1.0-candidate (0.x pre-freeze) ABI until a full-weight
 *     production model recipe is ported with parity against a reference engine.
 *   - SfTopologyConfig and vision_encode / vision_span_free are experimental
 *     (subject to change before 1.0 freeze).
 *
 * Design invariants:
 *   - Zero external deps (C11 stddef.h / stdint.h); coarse-grained step() boundary;
 *     zero hot-path heap allocs in step()/draft_*(); backend-agnostic (CPU_MOCK/CUDA/HIP/METAL).
 *   - Threading contract: probe_caps() may be called before and after core_create()
 *     from more than one thread over time and MUST be stateless. SfCore* and SfDrafter*
 *     are !Sync and non-reentrant: core_create, core_load_weights, slot_*, step, draft_*,
 *     and core_destroy MUST run on the dedicated engine thread; core_describe() and
 *     core_capabilities_json() are snapshotted once at startup before HTTP traffic.
 *   - Output-struct sizing contract: v1 output structs (SfIsaCaps, SfDeviceCaps,
 *     SfModelDesc, SfSlotStats, SfDrafterDesc) have frozen baseline sizes; v1.x extensions
 *     use sf_core_query_extension_v1() or capability-gated flags. Callers set
 *     out->struct_size = sizeof(*out) and abi_version = SF_ABI_VERSION; cores MUST check
 *     out->struct_size >= sizeof(*out) before writing and write sizeof(*out) + SF_ABI_VERSION.
 *   - Error string contract: core_last_error(core) returns NUL-terminated UTF-8 and NEVER
 *     NULL ("" if none). core == NULL returns thread-local error from probe_caps() or failed
 *     core_create(). Pointers stay valid until next call on that core/thread or core_destroy.
 *   - Execution scope (v1.0-candidate): SfCoreVtableV1.step drives SF_EXEC_CAUSAL_LM,
 *     SF_EXEC_MULTIMODAL_LM (HTTP vision experimental), and SF_EXEC_DECISION_HEAD;
 *     non-LLM kinds attach extension tables via sf_core_query_extension_v1().
 */
#ifndef SUBFRAME_CORE_H
#define SUBFRAME_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define SF_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define SF_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define SF_STATIC_ASSERT(cond, msg)
#endif

#define SF_ABI_VERSION_MAJOR 1u
#define SF_ABI_VERSION_MINOR 0u
#define SF_ABI_VERSION ((SF_ABI_VERSION_MAJOR << 16u) | SF_ABI_VERSION_MINOR)

#define SF_INVALID_SLOT_ID UINT32_MAX

/* Status codes (stored as int32_t SfStatus) */
typedef int32_t SfStatus;

enum SfStatusCode {
    SF_OK                       = 0,
    SF_ERR_INVALID_ARG          = -1,
    SF_ERR_ABI_MISMATCH         = -2,
    SF_ERR_OUT_OF_MEMORY        = -3,
    SF_ERR_NO_FREE_SLOTS        = -4,
    SF_ERR_INVALID_SLOT         = -5,
    SF_ERR_UNSUPPORTED          = -6,
    SF_ERR_IO                   = -7,
    SF_ERR_BACKEND              = -8,
    SF_ERR_WEIGHTS              = -9,
    SF_ERR_STATE_NOT_REPLAYABLE = -10,
    SF_ERR_BUFFER_TOO_SMALL     = -11,
    SF_ERR_INTERNAL             = -12
};

/* Backend, ISA, and Device Capabilities (split ISA vs runtime SKU/probe) */
enum SfBackendKind {
    SF_BACKEND_CPU_MOCK = 0u,
    SF_BACKEND_CUDA     = 1u,
    SF_BACKEND_HIP      = 2u,
    SF_BACKEND_METAL    = 3u
};

/* ISA feature bits (SfIsaCaps.feature_flags) */
#define SF_ISA_FEAT_FP16_MMA          (1ull << 0)
#define SF_ISA_FEAT_BF16_MMA          (1ull << 1)
#define SF_ISA_FEAT_FP8_MMA           (1ull << 2)
#define SF_ISA_FEAT_MXFP8             (1ull << 3)
#define SF_ISA_FEAT_FP4_MMA           (1ull << 4)  /* independent: sm_100/103/120/121 */
#define SF_ISA_FEAT_INT8_WMMA         (1ull << 5)
#define SF_ISA_FEAT_TCGEN05           (1ull << 6)  /* strictly sm_100/sm_103 (NOT sm_120/121) */
#define SF_ISA_FEAT_WMMA11            (1ull << 7)  /* RDNA3 gfx11xx */
#define SF_ISA_FEAT_WMMA12            (1ull << 8)  /* RDNA4 gfx12xx */
#define SF_ISA_FEAT_PDL               (1ull << 9)  /* CUDA Programmatic Dependent Launch */
#define SF_ISA_FEAT_METAL_TENSOR_UNIT (1ull << 10) /* Apple g17+ tensor units */
#define SF_ISA_FEAT_ASYNC_COPY        (1ull << 11) /* cp.async / TMA / async DMA */
#define SF_ISA_FEAT_WGMMA             (1ull << 12) /* Hopper sm_90a warp-group MMA */

/* Device runtime feature bits (SfDeviceCaps.runtime_flags) */
#define SF_DEV_FLAG_UNIFIED_MEMORY         (1ull << 0)
#define SF_DEV_FLAG_P2P_SAME_HOST          (1ull << 1)
#define SF_DEV_FLAG_METAL4_QUEUES          (1ull << 2)
#define SF_DEV_FLAG_ANE_AVAILABLE          (1ull << 3)
#define SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED (1ull << 4)
#define SF_DEV_FLAG_GRAPHS_SUPPORTED       (1ull << 5)
#define SF_DEV_FLAG_NVME_DIRECT            (1ull << 6)

typedef struct SfIsaCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backend_kind;    /* enum SfBackendKind */
    /* Numeric arch ID:
     *   CUDA:  sm version (e.g. 89, 90, 100, 103, 120, 121)
     *   HIP:   gfx decimal (e.g. 1100, 1103, 1200, 1201)
     *   Metal: Apple GPU generation (e.g. 16 for M4/g16, 17 for M5/g17)
     *   CPU:   0 */
    uint32_t arch_id;
    uint32_t arch_variant;    /* 1 = 'a'-suffix accelerated target (e.g. sm_90a/sm_121a), 0 = base */
    uint32_t wave_size;       /* 32 (CUDA/RDNA/Metal) or 64 (CDNA) */
    uint64_t feature_flags;   /* SF_ISA_FEAT_* bitmask */
} SfIsaCaps;

typedef struct SfDeviceCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_index;
    uint32_t sm_or_cu_count;      /* SMs (CUDA), CUs (HIP), GPU cores (Metal) */
    uint32_t os_major;            /* Host OS major version (e.g. macOS 15/26, Linux major) */
    uint32_t os_minor;
    uint64_t vram_bytes;          /* Dedicated VRAM or recommended working set */
    uint64_t uma_carveout_bytes;  /* Unified-memory carveout budget in bytes (0 if discrete VRAM) */
    uint64_t l2_bytes;            /* L2 / SLC cache size in bytes */
    uint64_t mem_bw_gbps_x10;     /* Measured or probed DRAM bandwidth * 10 (0 if unknown) */
    uint64_t runtime_flags;       /* SF_DEV_FLAG_* bitmask */
    char     device_name[64];     /* NUL-terminated descriptive name (for logs only, never branch) */
} SfDeviceCaps;

/* Multi-Rank Topology — EXPERIMENTAL (subject to change before 1.0 freeze) */
enum SfCommTransport {
    SF_COMM_NONE       = 0u,
    SF_COMM_PCIE_P2P   = 1u,
    SF_COMM_NVLINK     = 2u,
    SF_COMM_IPC        = 3u,
    SF_COMM_ROCE       = 4u,
    SF_COMM_ROCE_MULTI = 5u,
    SF_COMM_ROCE_RELAY = 6u
};

enum SfKvGroupMode {
    SF_KV_GROUP_EVEN_SHARD   = 0u, /* num_kv_heads divisible by tp_size */
    SF_KV_GROUP_REPLICATED   = 1u, /* full KV heads replicated per rank */
    SF_KV_GROUP_UNEVEN_SPLIT = 2u  /* explicit contiguous head-group range via kv_group_start/count */
};

/* Multi-rank TP/PP/EP topology descriptor passed by the shell to every rank
 * (coordinator rank 0 and follower ranks 1..world_size-1). */
typedef struct SfTopologyConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t tp_size;
    uint32_t pp_size;
    uint32_t ep_size;
    uint32_t tp_rank;
    uint32_t pp_rank;
    uint32_t ep_rank;
    uint32_t world_size;
    uint32_t global_rank;
    uint32_t comm_transport;      /* enum SfCommTransport */
    uint32_t kv_group_mode;       /* enum SfKvGroupMode */
    uint32_t kv_group_start;      /* first global KV head group owned by this rank */
    uint32_t kv_group_count;      /* number of contiguous KV head groups owned by this rank */
    uint32_t rendezvous_port;     /* 0 if single-rank */
    uint32_t _pad0;
    const char *rendezvous_addr;  /* optional NUL-terminated addr/iface (@name resolved by caller) */
    const void *comm_ext;         /* optional core-defined collective bootstrap struct */
} SfTopologyConfig;

/* Model & Execution Descriptor */
enum SfExecutionKind {
    SF_EXEC_CAUSAL_LM     = 0u,
    SF_EXEC_MULTIMODAL_LM = 1u,
    SF_EXEC_DIFFUSION     = 2u,
    SF_EXEC_AUDIO_ENCODER = 3u,
    SF_EXEC_TTS_CODEC     = 4u,
    SF_EXEC_DECISION_HEAD = 5u
};

enum SfWeightFormat {
    SF_FMT_UNKNOWN      = 0u,
    SF_FMT_BF16         = 1u,
    SF_FMT_FP16         = 2u,
    SF_FMT_FP8_BLOCK128 = 3u,
    SF_FMT_MXFP8        = 4u,
    SF_FMT_NVFP4        = 5u,
    SF_FMT_EXL3         = 6u,
    SF_FMT_AWQ          = 7u,
    SF_FMT_GGML         = 8u,
    SF_FMT_MIXED        = 9u,   /* heterogeneous per-layer precision map */
    SF_FMT_CUSTOM       = 255u
};

enum SfVisionPlacement {
    SF_VISION_NONE        = 0u,
    SF_VISION_REPLICATED  = 1u,
    SF_VISION_STAGE0      = 2u,
    SF_VISION_LAST_RANK   = 3u,
    SF_VISION_HOST_STAGED = 4u
};

/* Hybrid state topology bits (SfModelDesc.state_flags) */
#define SF_STATE_PAGED_KV         (1ull << 0)
#define SF_STATE_RECURRENT_SSM    (1ull << 1) /* GDN / Mamba / RWKV */
#define SF_STATE_RECURRENT_REPLAY (1ull << 2) /* supports ReplaySSM auto-snapshot + commit_batch */
#define SF_STATE_MLA_LATENT       (1ull << 3)
#define SF_STATE_CONV_RING        (1ull << 4)
#define SF_STATE_AUX_EMBED_CONV   (1ull << 5) /* auxiliary per-layer embedding / conv state */
#define SF_STATE_LOOPED_STEPS     (1ull << 6) /* execution_steps != physical_layers */

/* Core capability bits (SfModelDesc.core_cap_flags) */
#define SF_CORE_CAP_SLOT_COW         (1ull << 0)
#define SF_CORE_CAP_SLOT_SPILL       (1ull << 1)
#define SF_CORE_CAP_IN_MODEL_MTP     (1ull << 2) /* native MTP executed inside SF_STEP_DECODE | USE_MTP */
#define SF_CORE_CAP_EXT_DRAFTER      (1ull << 3) /* supports draft_* hooks */
#define SF_CORE_CAP_VISION_ENCODE    (1ull << 4)
#define SF_CORE_CAP_LOGITS_TOPK      (1ull << 5) /* supports SF_STEP_FLAG_RETURN_TOPK + out_row_lse */
#define SF_CORE_CAP_BATCHED_PREFILL  (1ull << 6)
#define SF_CORE_CAP_DETERMINISTIC    (1ull << 7)

typedef struct SfModelDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t execution_kind;      /* enum SfExecutionKind */
    uint32_t weight_format;       /* enum SfWeightFormat */
    uint32_t physical_layers;
    uint32_t execution_steps;     /* >= physical_layers for looped models */
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t kv_page_tokens;      /* page size for prefix-cache alignment (0 if unpaged) */
    uint32_t max_batch_slots;     /* max concurrent active slots supported by core */
    uint32_t max_draft_width;     /* max K verified per slot in VERIFY_REPLAY / USE_MTP */
    uint32_t vision_placement;    /* enum SfVisionPlacement */
    uint64_t state_flags;         /* SF_STATE_* bitmask */
    uint64_t core_cap_flags;      /* SF_CORE_CAP_* bitmask */
    uint64_t weights_bytes;       /* loaded device/resident weight footprint */
    uint64_t kv_pool_bytes;
    uint64_t recurrent_pool_bytes;
    uint64_t scratch_arena_bytes;
    char     model_id[64];        /* NUL-terminated canonical model identifier */
} SfModelDesc;

/* Core Creation & Weight Loading (cold path) */
typedef struct SfCore SfCore;
typedef struct SfDrafter SfDrafter;
typedef struct SfVisionSpan SfVisionSpan;

/* Core creation flags (SfCoreCreateParams.flags) */
#define SF_CORE_CREATE_FLAG_DETERMINISTIC (1u << 0) /* select deterministic mode/kernels at load time */

typedef struct SfCoreCreateParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_index;
    uint32_t max_batch_slots;     /* requested max slots (0 = core default) */
    uint32_t max_seq_len;         /* requested context limit (0 = model default) */
    uint32_t flags;               /* SF_CORE_CREATE_FLAG_* bitmask (unknown bits rejected) */
    const SfTopologyConfig *topology; /* NULL for single-rank default */
    const char *core_options_json;    /* optional NUL-terminated JSON for core-specific tuning */
} SfCoreCreateParams;

typedef struct SfWeightLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t flags;               /* reserved, must be 0 in v1.0 */
    uint32_t _pad0;
    const char *model_dir;        /* NUL-terminated directory containing weights/config */
    const char *aux_dir;          /* optional auxiliary asset path (e.g. sidecar tables or drafter dir) */
    const char *spill_dir;        /* optional NVMe spill directory (NULL = disabled) */
} SfWeightLoadParams;

/* Opaque Slot Statistics */
typedef struct SfSlotStats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t active_slots;
    uint32_t free_slots;
    uint32_t kv_pages_used;
    uint32_t kv_pages_total;
    uint32_t spilled_slots;
    uint32_t _pad0;
} SfSlotStats;

/* Hot-Path Batch Execution (step) — ZERO heap allocs on decode replay */
enum SfStepMode {
    /* Ragged prompt/chunk prefill (1 or N distinct slots).
     * Compose SF_STEP_FLAG_PREFILL_NO_LOGITS on intermediate chunks to skip final norm/LM-head.
     * Compose SF_STEP_FLAG_RETURN_TOPK (+ SF_STEP_FLAG_ALL_ROW_LOGITS) for prefill KL. */
    SF_STEP_PREFILL       = 0u,
    /* Standard decode (1 token/slot) or core-owned native MTP when SF_STEP_FLAG_USE_MTP
     * is set. Compose SF_STEP_FLAG_RETURN_TOPK for decode KL or host stochastic sampling. */
    SF_STEP_DECODE        = 1u,
    /* Read-only / auto-snapshotted speculative verify of caller-supplied
     * [anchor, d_0..d_{k-1}] tokens per slot (no per-slot slot_snapshot needed on hot path).
     * Writes ALL total_tokens target argmax tokens into out_tokens (and optional top-K
     * logits + out_row_lse when SF_STEP_FLAG_RETURN_TOPK is set). Caller follows with a
     * single batched slot_commit_batch() call (accepted_tokens[i] == 0 rolls back slot i). */
    SF_STEP_VERIFY_REPLAY = 2u
};

#define SF_STEP_FLAG_DETERMINISTIC      (1u << 0)
#define SF_STEP_FLAG_USE_MTP            (1u << 1) /* valid on SF_STEP_DECODE when CORE_CAP_IN_MODEL_MTP */
#define SF_STEP_FLAG_RETURN_TOPK        (1u << 2) /* populate out_top_ids, out_top_logits, out_row_lse */
#define SF_STEP_FLAG_CAPTURE_PHASE      (1u << 3) /* populate SfStepTelemetry.phases (CLI --profile) */
#define SF_STEP_FLAG_ALL_ROW_LOGITS     (1u << 4) /* on PREFILL+RETURN_TOPK: emit all total_tokens rows */
#define SF_STEP_FLAG_PREFILL_NO_LOGITS  (1u << 5) /* on intermediate PREFILL chunks: skip final norm/LM-head */
/* Cores MUST reject unknown/reserved or unsupported SF_STEP_FLAG_* bits with SF_ERR_UNSUPPORTED. */

typedef struct SfStepInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mode;                /* enum SfStepMode */
    uint32_t flags;               /* SF_STEP_FLAG_* */
    uint32_t num_slots;           /* number of slots in this batch */
    uint32_t total_tokens;        /* sum(row_counts[0..num_slots]) */
    uint32_t top_k;               /* requested top-K per logit row (0 unless RETURN_TOPK) */
    uint32_t _pad0;
    const uint32_t *slot_ids;     /* [num_slots] active slot handles */
    const uint32_t *pos_offsets;  /* [num_slots] starting sequence position for each slot */
    const uint32_t *row_counts;   /* [num_slots] tokens submitted for each slot (1 for decode, K+1 for verify) */
    const uint32_t *token_ids;    /* [total_tokens] flattened input token IDs */
    /* Optional multimodal spans (both NULL for text-only steps):
     * vision_span_counts[i] gives how many spans belong to slot i;
     * vision_spans is flattened with length sum(vision_span_counts[0..num_slots]). */
    const uint32_t *vision_span_counts;
    SfVisionSpan *const *vision_spans;
} SfStepInput;

typedef struct SfStepOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;      /* capacity of out_tokens (>= total_tokens for verify, >= num_slots*(M+1) for MTP) */
    uint32_t out_topk_rows_cap;   /* row capacity of out_top_ids/out_top_logits/out_row_lse */
    /* Output layout by mode:
     *   SF_STEP_PREFILL:       out_tokens[i] = greedy next token for slot i (untouched if PREFILL_NO_LOGITS).
     *   SF_STEP_DECODE (plain):out_tokens[i] = greedy next token for slot i.
     *   SF_STEP_DECODE|USE_MTP:compacted accepted+bonus tokens in out_tokens; out_accepted_counts[i]
     *                          gives emitted count for slot i (1..max_draft_width+1), starting at
     *                          prefix sum of out_accepted_counts[0..i].
     *   SF_STEP_VERIFY_REPLAY: ALL total_tokens target argmax tokens written 1:1 with token_ids
     *                          (out_accepted_counts unused; shell compares drafts & calls slot_commit_batch). */
    uint32_t *out_tokens;         /* caller-owned flat buffer */
    uint32_t *out_accepted_counts;/* [num_slots] caller-owned (required for DECODE|USE_MTP; NULL otherwise) */
    /* Optional top-K logits output (all three NULL unless SF_STEP_FLAG_RETURN_TOPK):
     *   out_top_ids:    [row * top_k + k] descending-logit token IDs
     *   out_top_logits: [row * top_k + k] descending RAW FP32 logits (not softmaxed)
     *   out_row_lse:    [row] FP32 log-sum-exp over the real vocabulary so
     *                   log_prob = (double)out_top_logits[row*top_k+k] - (double)out_row_lse[row]
     *                   is exact for Top-and-KLD (float64) and host seeded sampling. */
    uint32_t *out_top_ids;
    float    *out_top_logits;
    float    *out_row_lse;
} SfStepOutput;

/* Telemetry & Per-Phase Profiling Hook (caller-owned ring, zero allocs) */
typedef struct SfPhaseSample {
    uint32_t phase_id;            /* core-defined stable ID */
    uint32_t launches;            /* GPU kernel launches in this phase */
    uint64_t duration_ns;         /* GPU or host duration in nanoseconds */
    char     name[24];            /* NUL-terminated short phase label */
} SfPhaseSample;

typedef struct SfStepTelemetry {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t graphs_replayed;     /* number of CUDA/HIP graphs or Metal CBs replayed */
    uint32_t total_launches;      /* total kernel launches inside this step */
    uint32_t kv_pages_used;
    uint32_t phases_cap;          /* capacity of caller-owned phases array */
    uint32_t phases_written;      /* written by core (only when SF_STEP_FLAG_CAPTURE_PHASE) */
    uint32_t _pad0;
    uint64_t core_host_ns;        /* wall-clock host overhead inside core */
    uint64_t gpu_step_ns;         /* measured GPU step duration (0 if not captured) */
    SfPhaseSample *phases;        /* caller-owned array [phases_cap], may be NULL */
} SfStepTelemetry;

/* Optional External Drafter Hooks (external speculative draft models) */
#define SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB (1u << 0)
#define SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT     (1u << 1)
#define SF_DRAFTER_FLAG_EMITS_CONFIDENCES       (1u << 2)
#define SF_DRAFTER_FLAG_SUPPORTS_SPILL          (1u << 3)
#define SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB  (1u << 4)

typedef struct SfDraftLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;
    uint32_t flags;
    const char *drafter_dir;      /* NUL-terminated directory with drafter weights */
} SfDraftLoadParams;

typedef struct SfDrafterDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;     /* max K proposed per slot */
    uint32_t step1_width;         /* single-pass draft block width (<= max_draft_width; 0 if single-stage) */
    uint32_t est_draft_us;        /* estimated single draft_propose() latency in us */
    uint32_t drafter_flags;       /* SF_DRAFTER_FLAG_* bitmask */
} SfDrafterDesc;

typedef struct SfDraftProposeInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t num_slots;
    uint32_t flags;
    const uint32_t *slot_ids;     /* [num_slots] */
    const uint32_t *pos_offsets;  /* [num_slots] current sequence position for each slot */
    const uint32_t *anchor_tokens;/* [num_slots] last committed token per slot */
    const uint32_t *target_widths;/* [num_slots] requested K per slot (from adaptive width controller) */
} SfDraftProposeInput;

typedef struct SfDraftProposeOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;
    uint32_t _pad0;
    uint32_t *out_draft_tokens;   /* flattened [sum(out_widths)] caller-owned */
    uint32_t *out_widths;         /* [num_slots] actual drafted K per slot */
    float    *out_confidences;    /* optional [sum(out_widths)] confidence values; may be NULL */
} SfDraftProposeOutput;

/* Optional Multimodal / Vision Pre-Encode Hook — EXPERIMENTAL */
enum SfTensorDtype {
    SF_DTYPE_U8   = 0u,
    SF_DTYPE_FP16 = 1u,
    SF_DTYPE_BF16 = 2u,
    SF_DTYPE_FP32 = 3u
};

typedef struct SfVisionInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t dtype;               /* enum SfTensorDtype */
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t insert_token_pos;    /* token position in prompt where span embeds */
    uint32_t _pad0;
    uint64_t data_bytes;
    const void *data;             /* caller-owned pixel/patch bytes */
} SfVisionInput;

/* Core Vtable v1 — Single Entrypoint Exported by Every Core Library */
typedef struct SfCoreVtableV1 {
    uint32_t struct_size;
    uint32_t abi_version;         /* must match SF_ABI_VERSION major; minor >= 0 */

    /* Discovery & Lifecycle (cold; core_last_error(NULL) uses thread-local error) */
    SfStatus (*probe_caps)(uint32_t device_index, SfIsaCaps *out_isa, SfDeviceCaps *out_dev);
    SfStatus (*core_create)(const SfCoreCreateParams *params, SfCore **out_core);
    SfStatus (*core_load_weights)(SfCore *core, const SfWeightLoadParams *params);
    SfStatus (*core_describe)(const SfCore *core, SfModelDesc *out_desc);
    SfStatus (*core_capabilities_json)(const SfCore *core, char *buf, size_t buf_cap, size_t *out_len);
    void     (*core_destroy)(SfCore *core);
    const char *(*core_last_error)(const SfCore *core);

    /* Explicit Opaque KV / Recurrent State Slot Operations */
    SfStatus (*slot_alloc)(SfCore *core, uint32_t *out_slot_id);
    SfStatus (*slot_free)(SfCore *core, uint32_t slot_id);
    SfStatus (*slot_reset)(SfCore *core, uint32_t slot_id);
    /* Clone prefix [0..prefix_tokens): prefix_tokens > src_seq_len -> SF_ERR_INVALID_ARG;
     * prefix_tokens < src_seq_len on SF_STATE_RECURRENT_SSM w/o checkpoints -> SF_ERR_STATE_NOT_REPLAYABLE. */
    SfStatus (*slot_clone_cow)(SfCore *core, uint32_t src_slot_id, uint32_t prefix_tokens, uint32_t *out_dst_slot_id);
    SfStatus (*slot_snapshot)(SfCore *core, uint32_t slot_id);
    /* Batched commit post-VERIFY_REPLAY: 0 rolls back, >0 commits; preflight-validated. */
    SfStatus (*slot_commit_batch)(SfCore *core, const uint32_t *slot_ids,
                                  const uint32_t *accepted_tokens, uint32_t num_slots);
    SfStatus (*slot_rollback)(SfCore *core, uint32_t slot_id);
    SfStatus (*slot_spill)(SfCore *core, uint32_t slot_id);
    SfStatus (*slot_restore)(SfCore *core, uint32_t slot_id);
    SfStatus (*slot_stats)(const SfCore *core, SfSlotStats *out_stats);

    /* Hot-Path Unified Batch Execution */
    SfStatus (*step)(SfCore *core, const SfStepInput *in, SfStepOutput *out, SfStepTelemetry *opt_tel);

    /* Optional External Drafter Hooks (all NULL if !(core_cap_flags & SF_CORE_CAP_EXT_DRAFTER)) */
    SfStatus (*draft_load)(SfCore *core, const SfDraftLoadParams *params,
                           SfDrafter **out_drafter, SfDrafterDesc *out_desc);
    void     (*draft_destroy)(SfCore *core, SfDrafter *drafter);
    SfStatus (*draft_reset_slot)(SfCore *core, SfDrafter *drafter, uint32_t slot_id);
    SfStatus (*draft_clone_slot)(SfCore *core, SfDrafter *drafter,
                                 uint32_t src_slot_id, uint32_t dst_slot_id, uint32_t prefix_tokens);
    /* Absorb target hidden-state taps post-PREFILL (chunk_tokens) and post-slot_commit_batch. */
    SfStatus (*draft_absorb)(SfCore *core, SfDrafter *drafter, const uint32_t *slot_ids,
                             const uint32_t *accepted_counts, uint32_t num_slots);
    SfStatus (*draft_propose)(SfCore *core, SfDrafter *drafter,
                              const SfDraftProposeInput *in, SfDraftProposeOutput *out);
    SfStatus (*draft_spill)(SfCore *core, SfDrafter *drafter, uint32_t slot_id);
    SfStatus (*draft_restore)(SfCore *core, SfDrafter *drafter, uint32_t slot_id);

    /* Optional Multimodal / Vision Hooks — EXPERIMENTAL (subject to change before 1.0 freeze).
     * Both pointers must be NULL if !(core_cap_flags & SF_CORE_CAP_VISION_ENCODE). */
    SfStatus (*vision_encode)(SfCore *core, const SfVisionInput *in, SfVisionSpan **out_span);
    void     (*vision_span_free)(SfCore *core, SfVisionSpan *span);
} SfCoreVtableV1;

/* Dynamic/static export symbol every core implements */
const SfCoreVtableV1 *sf_core_export_v1(void);

/* Optional Named Extension Query (additive v1.x extension tables) */
typedef struct SfExtensionHeader {
    uint32_t struct_size;
    uint32_t abi_version;
} SfExtensionHeader;

/* Optional export symbol returning static extension tables without altering SfCoreVtableV1.
 * Additive v1.x extension tables live in subframe_ext.h (auto-included below when present). */
const void *sf_core_query_extension_v1(const char *ext_id);

/* Compile-Time ABI Layout Assertions (mirrored in crates/rk-abi) */
SF_STATIC_ASSERT(sizeof(SfExtensionHeader) == 8u, "SfExtensionHeader size");
SF_STATIC_ASSERT(sizeof(SfIsaCaps) == 32u, "SfIsaCaps size");
SF_STATIC_ASSERT(offsetof(SfIsaCaps, feature_flags) == 24u, "SfIsaCaps.feature_flags offset");
SF_STATIC_ASSERT(sizeof(SfDeviceCaps) == 128u, "SfDeviceCaps size");
SF_STATIC_ASSERT(offsetof(SfDeviceCaps, vram_bytes) == 24u, "SfDeviceCaps.vram_bytes offset");
SF_STATIC_ASSERT(offsetof(SfDeviceCaps, device_name) == 64u, "SfDeviceCaps.device_name offset");
SF_STATIC_ASSERT(sizeof(SfModelDesc) == 160u, "SfModelDesc size");
SF_STATIC_ASSERT(offsetof(SfModelDesc, state_flags) == 48u, "SfModelDesc.state_flags offset");
SF_STATIC_ASSERT(offsetof(SfModelDesc, model_id) == 96u, "SfModelDesc.model_id offset");
SF_STATIC_ASSERT(sizeof(SfSlotStats) == 32u, "SfSlotStats size");
SF_STATIC_ASSERT(sizeof(SfPhaseSample) == 40u, "SfPhaseSample size");
SF_STATIC_ASSERT(offsetof(SfPhaseSample, duration_ns) == 8u, "SfPhaseSample.duration_ns offset");
SF_STATIC_ASSERT(offsetof(SfPhaseSample, name) == 16u, "SfPhaseSample.name offset");
SF_STATIC_ASSERT(sizeof(SfDrafterDesc) == 24u, "SfDrafterDesc size");

#if UINTPTR_MAX == UINT64_MAX
SF_STATIC_ASSERT(sizeof(SfTopologyConfig) == 80u, "SfTopologyConfig size");
SF_STATIC_ASSERT(offsetof(SfTopologyConfig, kv_group_start) == 48u, "SfTopologyConfig.kv_group_start offset");
SF_STATIC_ASSERT(offsetof(SfTopologyConfig, rendezvous_addr) == 64u, "SfTopologyConfig.rendezvous_addr offset");
SF_STATIC_ASSERT(sizeof(SfCoreCreateParams) == 40u, "SfCoreCreateParams size");
SF_STATIC_ASSERT(offsetof(SfCoreCreateParams, topology) == 24u, "SfCoreCreateParams.topology offset");
SF_STATIC_ASSERT(sizeof(SfWeightLoadParams) == 40u, "SfWeightLoadParams size");
SF_STATIC_ASSERT(offsetof(SfWeightLoadParams, model_dir) == 16u, "SfWeightLoadParams.model_dir offset");
SF_STATIC_ASSERT(sizeof(SfStepInput) == 80u, "SfStepInput size");
SF_STATIC_ASSERT(offsetof(SfStepInput, slot_ids) == 32u, "SfStepInput.slot_ids offset");
SF_STATIC_ASSERT(offsetof(SfStepInput, vision_span_counts) == 64u, "SfStepInput.vision_span_counts offset");
SF_STATIC_ASSERT(sizeof(SfStepOutput) == 56u, "SfStepOutput size");
SF_STATIC_ASSERT(offsetof(SfStepOutput, out_tokens) == 16u, "SfStepOutput.out_tokens offset");
SF_STATIC_ASSERT(offsetof(SfStepOutput, out_row_lse) == 48u, "SfStepOutput.out_row_lse offset");
SF_STATIC_ASSERT(sizeof(SfStepTelemetry) == 56u, "SfStepTelemetry size");
SF_STATIC_ASSERT(offsetof(SfStepTelemetry, core_host_ns) == 32u, "SfStepTelemetry.core_host_ns offset");
SF_STATIC_ASSERT(offsetof(SfStepTelemetry, phases) == 48u, "SfStepTelemetry.phases offset");
SF_STATIC_ASSERT(sizeof(SfDraftLoadParams) == 24u, "SfDraftLoadParams size");
SF_STATIC_ASSERT(offsetof(SfDraftLoadParams, drafter_dir) == 16u, "SfDraftLoadParams.drafter_dir offset");
SF_STATIC_ASSERT(sizeof(SfDraftProposeInput) == 48u, "SfDraftProposeInput size");
SF_STATIC_ASSERT(offsetof(SfDraftProposeInput, pos_offsets) == 24u, "SfDraftProposeInput.pos_offsets offset");
SF_STATIC_ASSERT(sizeof(SfDraftProposeOutput) == 40u, "SfDraftProposeOutput size");
SF_STATIC_ASSERT(offsetof(SfDraftProposeOutput, out_draft_tokens) == 16u, "SfDraftProposeOutput.out_draft_tokens offset");
SF_STATIC_ASSERT(sizeof(SfVisionInput) == 48u, "SfVisionInput size");
SF_STATIC_ASSERT(offsetof(SfVisionInput, data_bytes) == 32u, "SfVisionInput.data_bytes offset");
SF_STATIC_ASSERT(offsetof(SfVisionInput, data) == 40u, "SfVisionInput.data offset");
SF_STATIC_ASSERT(sizeof(SfCoreVtableV1) == 232u, "SfCoreVtableV1 size");
SF_STATIC_ASSERT(offsetof(SfCoreVtableV1, probe_caps) == 8u, "SfCoreVtableV1.probe_caps offset");
SF_STATIC_ASSERT(offsetof(SfCoreVtableV1, slot_commit_batch) == 104u, "SfCoreVtableV1.slot_commit_batch offset");
SF_STATIC_ASSERT(offsetof(SfCoreVtableV1, step) == 144u, "SfCoreVtableV1.step offset");
SF_STATIC_ASSERT(offsetof(SfCoreVtableV1, draft_clone_slot) == 176u, "SfCoreVtableV1.draft_clone_slot offset");
SF_STATIC_ASSERT(offsetof(SfCoreVtableV1, vision_encode) == 216u, "SfCoreVtableV1.vision_encode offset");
#endif

#ifdef __cplusplus
}
#endif

/* Auto-include additive v1.x extensions when subframe_ext.h is alongside this header. */
#if defined(__has_include)
#if __has_include("subframe_ext.h")
#include "subframe_ext.h"
#endif
#else
#include "subframe_ext.h"
#endif

#endif /* SUBFRAME_CORE_H */
