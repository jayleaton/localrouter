/*
 * subframe_ext.h — SubFrame C11 Model Core ABI v1.x Additive Extensions
 *
 * Included automatically from subframe_core.h when present in the include path,
 * and safe to include directly. Every extension table here is discovered
 * dynamically via sf_core_query_extension_v1(ext_id) without altering
 * SfCoreVtableV1 or any frozen v1.0-candidate baseline struct layout.
 *
 * Design invariants:
 *   - Zero external deps beyond subframe_core.h (C11 stddef.h / stdint.h).
 *   - Every extension struct starts with SfExtensionHeader (struct_size, abi_version).
 *   - Zero implicit compiler padding (clean under -Wpadded in C11 and C++17).
 */
#ifndef SUBFRAME_EXT_H
#define SUBFRAME_EXT_H

#include "subframe_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------------------
 * Sampling & Sampled-Draft Extensions (v1.x)
 * -------------------------------------------------------------------------- */

/* Opt-in v1.x extension for per-slot stochastic sampling inside step() (including USE_MTP). */
#define SF_EXT_SAMPLING_STEP_V1 "subframe.sampling_step.v1"
/* Opt-in v1.x extension for per-slot keyed stochastic draft proposal. */
#define SF_EXT_SAMPLED_DRAFT_V1 "subframe.sampled_draft.v1"

typedef struct SfSlotSamplingParamsV1 {
    float    temperature; /* <= 0.0f selects greedy argmax for this slot */
    float    top_p;       /* nucleus threshold in (0, 1]; 1.0f disables */
    float    min_p;       /* relative probability floor in [0, 1); 0.0f disables */
    uint32_t top_k;       /* 0 means full vocab / core default */
    uint64_t seed;        /* per-step deterministic PRNG seed */
} SfSlotSamplingParamsV1;

typedef struct SfSamplingStepExtV1 {
    SfExtensionHeader header;
    SfStatus (*step_sampled)(SfCore *core, const SfStepInput *in,
                             const SfSlotSamplingParamsV1 *slot_sampling,
                             SfStepOutput *out, SfStepTelemetry *opt_tel);
} SfSamplingStepExtV1;

typedef struct SfDraftProposeSampledExtV1 {
    SfExtensionHeader header;
    SfStatus (*draft_propose_sampled)(SfCore *core, SfDrafter *drafter,
                                      const SfDraftProposeInput *in,
                                      const SfSlotSamplingParamsV1 *slot_sampling,
                                      SfDraftProposeOutput *out);
} SfDraftProposeSampledExtV1;

/* --------------------------------------------------------------------------
 * Startup / Reload Warmup Extension (v1.x)
 * -------------------------------------------------------------------------- */

/* Opt-in v1.x extension for explicit post-load warmup / graph capture / communicator prime. */
#define SF_EXT_WARMUP_V1 "subframe.warmup.v1"

#define SF_WARMUP_FLAG_DETERMINISTIC (1u << 0) /* mirror SF_CORE_CREATE_FLAG_DETERMINISTIC */

typedef struct SfWarmupParamsV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_batch_slots;  /* upper bound on concurrent slots to warm (0 = core default) */
    uint32_t max_seq_len;      /* upper bound on sequence length / KV pages to warm (0 = core default) */
    uint32_t max_draft_width;  /* upper bound on speculative draft K to warm (0 = no draft / core default) */
    uint32_t flags;            /* SF_WARMUP_FLAG_* bitmask */
} SfWarmupParamsV1;

typedef struct SfWarmupExtV1 {
    SfExtensionHeader header;
    /*
     * Run post-load warmup (graph capture, communicator prime, kernel JIT/autotune)
     * BEFORE the shell marks the server or distributed rank ready for traffic.
     *
     * Contract:
     *   - Invoked on the dedicated engine thread after core_load_weights() and
     *     optional draft_load() (passing opt_drafter when loaded, else NULL).
     *   - In multi-rank TP/PP setups, invoked in lockstep on every rank before Ready.
     *   - MUST leave zero live request slots allocated (active_slots == 0) on SF_OK.
     *   - Any non-OK status aborts startup or reload cleanly without marking Ready.
     */
    SfStatus (*core_warmup)(SfCore *core, SfDrafter *opt_drafter,
                            const SfWarmupParamsV1 *params);
} SfWarmupExtV1;

/* --------------------------------------------------------------------------
 * Core Per-Step Limits Extension (v1.x)
 * -------------------------------------------------------------------------- */

/* Opt-in v1.x extension exposing hard per-step verify/prefill/logit caps. */
#define SF_EXT_CORE_LIMITS_V1 "subframe.core_limits.v1"

typedef struct SfCoreLimitsV1 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_verify_tokens;  /* max total tokens in one VERIFY_REPLAY step (0 = core default) */
    uint32_t max_logit_rows;     /* max logit rows emitted per step (0 = core default) */
    uint32_t max_prefill_tokens; /* max total tokens in one PREFILL step (0 = core default) */
    uint32_t flags;              /* reserved additive flags; must be 0 */
} SfCoreLimitsV1;

typedef struct SfCoreLimitsExtV1 {
    SfExtensionHeader header;
    /*
     * Query hard per-step core limits (snapshotted once at startup alongside
     * core_describe()). Caller initializes out_limits->struct_size = sizeof(*out_limits)
     * and abi_version = SF_ABI_VERSION; core validates struct_size >= sizeof(*out_limits)
     * and writes sizeof(*out_limits) + SF_ABI_VERSION. Zero means no tighter cap.
     */
    SfStatus (*core_query_limits)(const SfCore *core, SfCoreLimitsV1 *out_limits);
} SfCoreLimitsExtV1;

/* Compile-Time Extension ABI Layout Assertions (mirrored in crates/rk-abi) */
SF_STATIC_ASSERT(sizeof(SfSlotSamplingParamsV1) == 24u, "SfSlotSamplingParamsV1 size");
SF_STATIC_ASSERT(offsetof(SfSlotSamplingParamsV1, seed) == 16u, "SfSlotSamplingParamsV1.seed offset");
SF_STATIC_ASSERT(sizeof(SfWarmupParamsV1) == 24u, "SfWarmupParamsV1 size");
SF_STATIC_ASSERT(offsetof(SfWarmupParamsV1, max_batch_slots) == 8u, "SfWarmupParamsV1.max_batch_slots offset");
SF_STATIC_ASSERT(offsetof(SfWarmupParamsV1, flags) == 20u, "SfWarmupParamsV1.flags offset");
SF_STATIC_ASSERT(sizeof(SfCoreLimitsV1) == 24u, "SfCoreLimitsV1 size");
SF_STATIC_ASSERT(offsetof(SfCoreLimitsV1, max_verify_tokens) == 8u, "SfCoreLimitsV1.max_verify_tokens offset");
SF_STATIC_ASSERT(offsetof(SfCoreLimitsV1, flags) == 20u, "SfCoreLimitsV1.flags offset");

#if UINTPTR_MAX == UINT64_MAX
SF_STATIC_ASSERT(sizeof(SfSamplingStepExtV1) == 16u, "SfSamplingStepExtV1 size");
SF_STATIC_ASSERT(offsetof(SfSamplingStepExtV1, step_sampled) == 8u, "SfSamplingStepExtV1.step_sampled offset");
SF_STATIC_ASSERT(sizeof(SfDraftProposeSampledExtV1) == 16u, "SfDraftProposeSampledExtV1 size");
SF_STATIC_ASSERT(offsetof(SfDraftProposeSampledExtV1, draft_propose_sampled) == 8u, "SfDraftProposeSampledExtV1.draft_propose_sampled offset");
SF_STATIC_ASSERT(sizeof(SfWarmupExtV1) == 16u, "SfWarmupExtV1 size");
SF_STATIC_ASSERT(offsetof(SfWarmupExtV1, core_warmup) == 8u, "SfWarmupExtV1.core_warmup offset");
SF_STATIC_ASSERT(sizeof(SfCoreLimitsExtV1) == 16u, "SfCoreLimitsExtV1 size");
SF_STATIC_ASSERT(offsetof(SfCoreLimitsExtV1, core_query_limits) == 8u, "SfCoreLimitsExtV1.core_query_limits offset");
#endif

#ifdef __cplusplus
}
#endif

#endif /* SUBFRAME_EXT_H */
