#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

inline float sum4(float a, float b, float c, float d) {
    return (a + b) + (c + d);
}
inline float tree_sum(float v) {
    v += simd_shuffle_xor(v, ushort(16));
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

#define GDN_BODY(HV, DV, REDUCE) \
    const uint hk = HV / 2u; \
    const uint d0 = lane * 4u; \
    float st[4]; \
    const size_t sbase = (size_t(HV) * 128u + DV) * 128u; \
    for (uint i = 0; i < 4u; i++) st[i] = state[sbase + d0 + i]; \
    for (uint t = 0; t < rows; t++) { \
        const float gc = g[t * 32u + HV]; \
        const float bc = beta[t * 32u + HV]; \
        const float vc = float(v[t * 4096u + HV * 128u + DV]); \
        float kc[4], qc[4]; \
        for (uint i = 0; i < 4u; i++) { \
            kc[i] = float(k[t * 2048u + hk * 128u + d0 + i]); \
            qc[i] = float(q[t * 2048u + hk * 128u + d0 + i]); \
        } \
        float kv_mem = 0.0f; \
        for (uint i = 0; i < 4u; i++) { st[i] = st[i] * gc; kv_mem = fma(st[i], kc[i], kv_mem); } \
        kv_mem = REDUCE(kv_mem); \
        const float delta = (vc - kv_mem) * bc; \
        float out = 0.0f; \
        for (uint i = 0; i < 4u; i++) { st[i] = fma(kc[i], delta, st[i]); out = fma(st[i], qc[i], out); } \
        out = REDUCE(out); \
        if (lane == 0u) y[t * 4096u + HV * 128u + DV] = bfloat(out); \
    } \
    for (uint i = 0; i < 4u; i++) state[sbase + d0 + i] = st[i];

kernel void gdn_chain_simd(
    device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]], device bfloat* v [[buffer(2)]],
    device float* g [[buffer(3)]], device float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint hv = tgp.z; const uint dv = tgp.y;
    if (hv >= 32u || dv >= 128u) return;
    GDN_BODY(hv, dv, simd_sum)
}

kernel void gdn_chain_sg4(
    device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]], device bfloat* v [[buffer(2)]],
    device float* g [[buffer(3)]], device float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint hv = tgp.z; const uint dv = tgp.y * 4u + sgi;
    if (hv >= 32u || dv >= 128u) return;
    GDN_BODY(hv, dv, simd_sum)
}

kernel void gdn_chain_sg8(
    device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]], device bfloat* v [[buffer(2)]],
    device float* g [[buffer(3)]], device float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint hv = tgp.z; const uint dv = tgp.y * 8u + sgi;
    if (hv >= 32u || dv >= 128u) return;
    GDN_BODY(hv, dv, simd_sum)
}

kernel void gdn_chain_xtree(
    device bfloat* q [[buffer(0)]], device bfloat* k [[buffer(1)]], device bfloat* v [[buffer(2)]],
    device float* g [[buffer(3)]], device float* beta [[buffer(4)]], device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant uint& rows [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint hv = tgp.z; const uint dv = tgp.y;
    if (hv >= 32u || dv >= 128u) return;
    const uint hk = hv / 2u;
    const uint d0 = lane * 4u;
    float st[4];
    const size_t sbase = (size_t(hv) * 128u + dv) * 128u;
    for (uint i = 0; i < 4u; i++) st[i] = state[sbase + d0 + i];
    for (uint t = 0; t < rows; t++) {
        const float gc = g[t * 32u + hv];
        const float bc = beta[t * 32u + hv];
        const float vc = float(v[t * 4096u + hv * 128u + dv]);
        float kc[4], qc[4];
        for (uint i = 0; i < 4u; i++) {
            kc[i] = float(k[t * 2048u + hk * 128u + d0 + i]);
            qc[i] = float(q[t * 2048u + hk * 128u + d0 + i]);
        }
        float kv_mem = 0.0f;
        for (uint i = 0; i < 4u; i++) { st[i] = st[i] * gc; kv_mem = fma(st[i], kc[i], kv_mem); }
        kv_mem = tree_sum(kv_mem);
        const float delta = (vc - kv_mem) * bc;
        float out = 0.0f;
        for (uint i = 0; i < 4u; i++) { st[i] = fma(kc[i], delta, st[i]); out = fma(st[i], qc[i], out); }
        out = tree_sum(out);
        if (lane == 0u) y[t * 4096u + hv * 128u + dv] = bfloat(out);
    }
    for (uint i = 0; i < 4u; i++) state[sbase + d0 + i] = st[i];
}
