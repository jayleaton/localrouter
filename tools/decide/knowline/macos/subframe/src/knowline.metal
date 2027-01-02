#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------------------
// Tensor-op GEMMs (M5 tensor units). M, N, K are multiples of 64.
// C[M,N] = A[M,K] @ W[N,K]^T  (NT)
// Tiles are walked in BM x BN blocks to keep both A and W tiles cache-resident.
// ---------------------------------------------------------------------------
kernel void gemm_nt_bf16(
    device bfloat* A [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& m_tiles [[buffer(6)]],
    constant uint& n_tiles [[buffer(7)]],
    constant uint& BM [[buffer(8)]],
    constant uint& BN [[buffer(9)]],
    constant uint& nb [[buffer(10)]],
    uint tid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint block = tid / (BM * BN);
    const uint within = tid % (BM * BN);
    const uint bm = block / nb;
    const uint bn = block % nb;
    const uint m_tile = bm * BM + within / BN;
    const uint n_tile = bn * BN + within % BN;
    if (m_tile >= m_tiles || n_tile >= n_tiles) return;
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    auto tA = mA.slice(0, m_tile * 64);
    auto mWt = mW.slice(0, n_tile * 64);
    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    op.run(tA, mWt, tC);
}

kernel void gemm_nt_f32(
    device bfloat* A [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& m_tiles [[buffer(6)]],
    constant uint& n_tiles [[buffer(7)]],
    constant uint& BM [[buffer(8)]],
    constant uint& BN [[buffer(9)]],
    constant uint& nb [[buffer(10)]],
    uint tid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint block = tid / (BM * BN);
    const uint within = tid % (BM * BN);
    const uint bm = block / nb;
    const uint bn = block % nb;
    const uint m_tile = bm * BM + within / BN;
    const uint n_tile = bn * BN + within % BN;
    if (m_tile >= m_tiles || n_tile >= n_tiles) return;
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    auto tA = mA.slice(0, m_tile * 64);
    auto mWt = mW.slice(0, n_tile * 64);
    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    op.run(tA, mWt, tC);
}

// C[M,N] = A[M,K] @ B[K,N]  (NN)
kernel void gemm_nn_f32(
    device float* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& m_tiles [[buffer(6)]],
    constant uint& n_tiles [[buffer(7)]],
    constant uint& BM [[buffer(8)]],
    constant uint& BN [[buffer(9)]],
    constant uint& nb [[buffer(10)]],
    uint tid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint block = tid / (BM * BN);
    const uint within = tid % (BM * BN);
    const uint bm = block / nb;
    const uint bn = block % nb;
    const uint m_tile = bm * BM + within / BN;
    const uint n_tile = bn * BN + within % BN;
    if (m_tile >= m_tiles || n_tile >= n_tiles) return;
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    auto mB = tensor(B, dextents<int,2>{int(N), int(K)}, array<int,2>{1, int(N)});
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    auto tA = mA.slice(0, m_tile * 64);
    auto mBt = mB.slice(n_tile * 64, 0);
    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    op.run(tA, mBt, tC);
}

// ---------------------------------------------------------------------------
// Embedding lookup: ids [rows] u32, table [vocab, 2560] bf16 -> out [rows, 2560]
// ---------------------------------------------------------------------------
kernel void embed_bf16(
    device uint* ids [[buffer(0)]],
    device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_grid]]) {
    const uint total = rows * 2560u;
    for (uint i = tid; i < total; i += tpg) {
        const uint r = i / 2560u;
        const uint d = i % 2560u;
        out[i] = table[size_t(ids[r]) * 2560u + d];
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (zero-centered 1+w, f32 compute, bf16 out). One threadgroup per row.
// width is 2560 or 256; 256 threads per threadgroup.
// ---------------------------------------------------------------------------
kernel void rmsnorm(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgi [[threadgroup_position_in_grid]]) {
    if (tgi >= rows) return;
    const uint per = width / 256u;
    const uint base = tgi * width;
    float vals[32];
    float ss = 0.0f;
    for (uint i = 0; i < per; i++) {
        const uint idx = tid * per + i;
        const float v = float(x[base + idx]);
        vals[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += red[i];
    const float inv = rsqrt(total / float(width) + eps);
    for (uint i = 0; i < per; i++) {
        const uint idx = tid * per + i;
        out[base + idx] = bfloat(vals[i] * inv * (1.0f + float(w[idx])));
    }
}

// h_new = bf16(h + r) written back to h; out = rmsnorm(h_new, w)
kernel void rmsnorm_add(
    device bfloat* h [[buffer(0)]],
    device bfloat* r [[buffer(1)]],
    device bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgi [[threadgroup_position_in_grid]]) {
    if (tgi >= rows) return;
    const uint per = width / 256u;
    const uint base = tgi * width;
    float vals[32];
    float ss = 0.0f;
    for (uint i = 0; i < per; i++) {
        const uint idx = tid * per + i;
        const bfloat hv = bfloat(float(h[base + idx]) + float(r[base + idx]));
        h[base + idx] = hv;
        const float v = float(hv);
        vals[i] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float red[8];
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; i++) total += red[i];
    const float inv = rsqrt(total / float(width) + eps);
    for (uint i = 0; i < per; i++) {
        const uint idx = tid * per + i;
        out[base + idx] = bfloat(vals[i] * inv * (1.0f + float(w[idx])));
    }
}

// ---------------------------------------------------------------------------
// GDN: causal depthwise conv (kernel 4) + SiLU.
// qkv_raw [rows, 8192], conv_state [3, 8192], conv_w [8192, 4] -> out [rows, 8192]
// ---------------------------------------------------------------------------
kernel void conv_silu(
    device bfloat* qkv [[buffer(0)]],
    device bfloat* state [[buffer(1)]],
    device bfloat* cw [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint c = tgp.x * 256u + tid;
    const uint t = tgp.y;
    if (c >= 8192u || t >= rows) return;
    float acc = 0.0f;
    for (uint tap = 0; tap < 4u; tap++) {
        const int idx = int(t) + int(tap) - 3;
        const float xv = idx < 0 ? float(state[uint(idx + 3) * 8192u + c]) : float(qkv[uint(idx) * 8192u + c]);
        acc = fma(float(cw[c * 4u + tap]), xv, acc);
    }
    const float conv = float(bfloat(acc));
    const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-conv))));
    out[t * 8192u + c] = bfloat(conv * sig);
}

// Update conv_state to the last 3 inputs of [old_state(3), qkv(rows)].
kernel void conv_update(
    device bfloat* qkv [[buffer(0)]],
    device bfloat* state [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint c = tgp.x * 256u + tid;
    if (c >= 8192u) return;
    const bfloat s1 = state[1u * 8192u + c];
    const bfloat s2 = state[2u * 8192u + c];
    bfloat n0, n1, n2;
    if (rows >= 3u) {
        n0 = qkv[(rows - 3u) * 8192u + c];
        n1 = qkv[(rows - 2u) * 8192u + c];
        n2 = qkv[(rows - 1u) * 8192u + c];
    } else if (rows == 2u) {
        n0 = s2;
        n1 = qkv[0u * 8192u + c];
        n2 = qkv[1u * 8192u + c];
    } else {
        n0 = s1;
        n1 = s2;
        n2 = qkv[0u * 8192u + c];
    }
    state[0u * 8192u + c] = n0;
    state[1u * 8192u + c] = n1;
    state[2u * 8192u + c] = n2;
}

// Split conv_out into normalized q/k (16 heads x 128) and copy v (32 heads x 128).
kernel void gdn_split_norm(
    device bfloat* conv [[buffer(0)]],
    device bfloat* qn [[buffer(1)]],
    device bfloat* kn [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint h = tgp.z;
    if (t >= rows || h >= 16u) return;
    const uint d0 = lane * 4u;
    float qv[4], kv[4];
    float ssq = 0.0f, ssk = 0.0f;
    for (uint i = 0; i < 4u; i++) {
        qv[i] = float(conv[t * 8192u + h * 128u + d0 + i]);
        kv[i] = float(conv[t * 8192u + 2048u + h * 128u + d0 + i]);
        ssq = fma(qv[i], qv[i], ssq);
        ssk = fma(kv[i], kv[i], ssk);
    }
    ssq = simd_sum(ssq);
    ssk = simd_sum(ssk);
    const float invq = rsqrt(ssq / 128.0f + 1e-6f / 128.0f);
    const float invk = rsqrt(ssk / 128.0f + 1e-6f / 128.0f);
    const float sq = 1.0f / 128.0f;
    const float sk = 1.0f / metal::sqrt(128.0f);
    for (uint i = 0; i < 4u; i++) {
        const uint d = d0 + i;
        qn[t * 2048u + h * 128u + d] = bfloat(sq * float(bfloat(qv[i] * invq)));
        kn[t * 2048u + h * 128u + d] = bfloat(sk * float(bfloat(kv[i] * invk)));
    }
}

kernel void gdn_v_copy(
    device bfloat* conv [[buffer(0)]],
    device bfloat* v [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint h = tgp.z;
    if (t >= rows || h >= 32u) return;
    const uint d0 = lane * 4u;
    for (uint i = 0; i < 4u; i++) {
        const uint d = d0 + i;
        v[t * 4096u + h * 128u + d] = conv[t * 8192u + 4096u + h * 128u + d];
    }
}

// g = -exp(A_log) * softplus(a + dt_bias); beta = sigmoid(b)
kernel void gdn_gate(
    device bfloat* a [[buffer(0)]],
    device bfloat* b [[buffer(1)]],
    device bfloat* dt_bias [[buffer(2)]],
    device float* a_log [[buffer(3)]],
    device float* g [[buffer(4)]],
    device float* beta [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_grid]]) {
    const uint total = rows * 32u;
    for (uint idx = tid; idx < total; idx += tpg) {
        const uint t = idx / 32u;
        const uint hv = idx % 32u;
        const float av = float(a[t * 64u + hv]);
        const float s = float(bfloat(av + float(dt_bias[hv])));
        const float sp = float(bfloat(metal::max(s, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(s)))));
        g[t * 32u + hv] = metal::exp(-metal::exp(a_log[hv]) * sp);
        const float bv = float(b[t * 64u + hv]);
        beta[t * 32u + hv] = float(bfloat(1.0f / (1.0f + metal::exp(-bv))));
    }
}

// Gated delta rule recurrence. Grid (1, 128, 32), 32 threads; state [32,128,128] f32.
kernel void gdn_chain(
    device bfloat* q [[buffer(0)]],
    device bfloat* k [[buffer(1)]],
    device bfloat* v [[buffer(2)]],
    device float* g [[buffer(3)]],
    device float* beta [[buffer(4)]],
    device float* state [[buffer(5)]],
    device bfloat* y [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint hv = tgp.z;
    const uint dv = tgp.y;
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
        for (uint i = 0; i < 4u; i++) {
            st[i] = st[i] * gc;
            kv_mem = fma(st[i], kc[i], kv_mem);
        }
        kv_mem = simd_sum(kv_mem);
        const float delta = (vc - kv_mem) * bc;
        float out = 0.0f;
        for (uint i = 0; i < 4u; i++) {
            st[i] = fma(kc[i], delta, st[i]);
            out = fma(st[i], qc[i], out);
        }
        out = simd_sum(out);
        if (lane == 0u) y[t * 4096u + hv * 128u + dv] = bfloat(out);
    }
    for (uint i = 0; i < 4u; i++) state[sbase + d0 + i] = st[i];
}

// Gated RMSNorm over head_v_dim=128: out = bf16(bf16(y*inv) * weight_f32 * silu(z_f32))
kernel void gdn_norm_gate(
    device bfloat* y [[buffer(0)]],
    device bfloat* z [[buffer(1)]],
    device float* weight [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint hv = tgp.z;
    if (t >= rows || hv >= 32u) return;
    const uint d0 = lane * 4u;
    float yv[4];
    float ss = 0.0f;
    for (uint i = 0; i < 4u; i++) {
        yv[i] = float(y[t * 4096u + hv * 128u + d0 + i]);
        ss = fma(yv[i], yv[i], ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / 128.0f + 1e-6f);
    for (uint i = 0; i < 4u; i++) {
        const uint d = d0 + i;
        const float normed = float(bfloat(yv[i] * inv));
        const float zv = float(z[t * 4096u + hv * 128u + d]);
        const float silu = zv / (1.0f + metal::exp(-zv));
        out[t * 4096u + hv * 128u + d] = bfloat(normed * weight[d] * silu);
    }
}

// ---------------------------------------------------------------------------
// Full attention preparation: q/k RMSNorm + partial RoPE (64 dims), gate copy.
// ---------------------------------------------------------------------------
inline float rope_cos(uint pair, uint pos) {
    const float inv_freq = metal::pow(1e7f, -float(2u * pair) / 64.0f);
    return float(bfloat(metal::cos(float(pos) * inv_freq)));
}
inline float rope_sin(uint pair, uint pos) {
    const float inv_freq = metal::pow(1e7f, -float(2u * pair) / 64.0f);
    return float(bfloat(metal::sin(float(pos) * inv_freq)));
}

// q_raw [rows, 8192] -> q_out [rows, 16, 256], gate_out [rows, 16, 256]
kernel void attn_prep_q(
    device bfloat* qraw [[buffer(0)]],
    device bfloat* qnorm [[buffer(1)]],
    device uint* positions [[buffer(2)]],
    device bfloat* qout [[buffer(3)]],
    device bfloat* gateout [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint h = tgp.z;
    if (t >= rows || h >= 16u) return;
    const uint d0 = lane * 8u;
    const uint base = t * 8192u + h * 512u;
    threadgroup float buf[256];
    float ss = 0.0f;
    float qv[8];
    for (uint i = 0; i < 8u; i++) {
        qv[i] = float(qraw[base + d0 + i]);
        ss = fma(qv[i], qv[i], ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / 256.0f + 1e-6f);
    for (uint i = 0; i < 8u; i++) {
        const uint d = d0 + i;
        const float normed = float(bfloat(qv[i] * inv * (1.0f + float(qnorm[d]))));
        buf[d] = normed;
        gateout[t * 4096u + h * 256u + d] = qraw[base + 256u + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pos = positions[t];
    for (uint i = 0; i < 8u; i++) {
        const uint d = d0 + i;
        float out = buf[d];
        if (d < 64u) {
            const uint pair = d & 31u;
            const float x0 = buf[pair];
            const float x1 = buf[pair + 32u];
            const float c = rope_cos(pair, pos);
            const float s = rope_sin(pair, pos);
            out = d < 32u ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        qout[t * 4096u + h * 256u + d] = bfloat(out);
    }
}

// k_raw [rows, 1024], v_raw [rows, 1024] -> KV cache at positions[t]
kernel void attn_prep_kv(
    device bfloat* kraw [[buffer(0)]],
    device bfloat* vraw [[buffer(1)]],
    device bfloat* knorm [[buffer(2)]],
    device uint* positions [[buffer(3)]],
    device bfloat* kv [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& max_seq [[buffer(6)]],
    constant uint& k_base [[buffer(7)]],
    constant uint& v_base [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint kh = tgp.z;
    if (t >= rows || kh >= 4u) return;
    const uint d0 = lane * 8u;
    const uint base = t * 1024u + kh * 256u;
    threadgroup float buf[256];
    float ss = 0.0f;
    float kvv[8];
    for (uint i = 0; i < 8u; i++) {
        kvv[i] = float(kraw[base + d0 + i]);
        ss = fma(kvv[i], kvv[i], ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / 256.0f + 1e-6f);
    for (uint i = 0; i < 8u; i++) {
        const uint d = d0 + i;
        buf[d] = float(bfloat(kvv[i] * inv * (1.0f + float(knorm[d]))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pos = positions[t];
    const uint head_stride = max_seq * 256u;
    const uint koff = k_base + kh * head_stride + pos * 256u;
    const uint voff = v_base + kh * head_stride + pos * 256u;
    for (uint i = 0; i < 8u; i++) {
        const uint d = d0 + i;
        float out = buf[d];
        if (d < 64u) {
            const uint pair = d & 31u;
            const float x0 = buf[pair];
            const float x1 = buf[pair + 32u];
            const float c = rope_cos(pair, pos);
            const float s = rope_sin(pair, pos);
            out = d < 32u ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        kv[koff + d] = bfloat(out);
        kv[voff + d] = vraw[base + d];
    }
}

// Gather 4 query heads of a sub-chunk into A [rows, 256] and gate G [rows, 256].
// rows = 4 * sub_rows_pad; row r maps to qh_in_group = r / sub_rows, row_index = r % sub_rows.
kernel void gather_q_sub(
    device bfloat* q [[buffer(0)]],
    device bfloat* gate [[buffer(1)]],
    device bfloat* A [[buffer(2)]],
    device bfloat* G [[buffer(3)]],
    constant uint& r0 [[buffer(4)]],
    constant uint& sub_rows [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& kh [[buffer(7)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint r = tgp.y;
    const uint d = tid;
    if (r >= rows || d >= 256u) return;
    const uint sub_pad = rows / 4u;
    const uint qh_in_group = r / sub_pad;
    const uint row_index = r % sub_pad;
    if (row_index >= sub_rows) {
        A[r * 256u + d] = bfloat(0.0f);
        G[r * 256u + d] = bfloat(0.0f);
        return;
    }
    const uint src = (r0 + row_index) * 4096u + (kh * 4u + qh_in_group) * 256u + d;
    A[r * 256u + d] = q[src];
    G[r * 256u + d] = gate[src];
}

// Causal softmax over scores [rows, maxpos] f32 -> P [rows, maxpos] f32.
kernel void attn_softmax(
    device float* scores [[buffer(0)]],
    device float* P [[buffer(1)]],
    constant uint& pos0 [[buffer(2)]],
    constant uint& sub_rows [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& maxpos [[buffer(5)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint r = tgp.y;
    if (r >= rows) return;
    const uint sub_pad = rows / 4u;
    const uint row_index = r % sub_pad;
    const uint base = r * maxpos;
    if (row_index >= sub_rows) {
        for (uint k = tid; k < maxpos; k += 256u) P[base + k] = 0.0f;
        return;
    }
    const uint pos = pos0 + row_index;
    const uint limit = min(pos + 1u, maxpos);
    const float scale = 1.0f / 16.0f;
    threadgroup float red[256];
    float lmax = -INFINITY;
    for (uint k = tid; k < limit; k += 256u) lmax = metal::max(lmax, scores[base + k] * scale);
    red[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float shared = 0.0f;
    if (tid == 0u) {
        float m = -INFINITY;
        for (uint i = 0; i < 256u; i++) m = metal::max(m, red[i]);
        shared = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = shared;
    float lsum = 0.0f;
    for (uint k = tid; k < limit; k += 256u) lsum += metal::exp(scores[base + k] * scale - mx);
    red[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s = 0.0f;
        for (uint i = 0; i < 256u; i++) s += red[i];
        shared = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / shared;
    for (uint k = tid; k < maxpos; k += 256u) {
        P[base + k] = k < limit ? metal::exp(scores[base + k] * scale - mx) * inv : 0.0f;
    }
}

// attn_f32 [rows, 256] * sigmoid(gate) -> attn_out [rows, 4096]
kernel void attn_gate_out(
    device float* attn [[buffer(0)]],
    device bfloat* gate [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& r0 [[buffer(3)]],
    constant uint& sub_rows [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& kh [[buffer(6)]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint tid = tid3.x;
    const uint r = tgp.y;
    const uint d = tid;
    if (r >= rows || d >= 256u) return;
    const uint sub_pad = rows / 4u;
    const uint qh_in_group = r / sub_pad;
    const uint row_index = r % sub_pad;
    if (row_index >= sub_rows) return;
    const float g = float(gate[r * 256u + d]);
    const float sig = 1.0f / (1.0f + metal::exp(-g));
    out[(r0 + row_index) * 4096u + (kh * 4u + qh_in_group) * 256u + d] = bfloat(attn[r * 256u + d] * sig);
}

// Decode / small-row attention: one threadgroup per (row, qhead), 32 threads.
kernel void attn_decode(
    device bfloat* q [[buffer(0)]],
    device bfloat* gate [[buffer(1)]],
    device bfloat* kv [[buffer(2)]],
    device uint* positions [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& max_seq [[buffer(6)]],
    constant uint& k_base [[buffer(7)]],
    constant uint& v_base [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]) {
    const uint t = tgp.y;
    const uint qh = tgp.z;
    if (t >= rows || qh >= 16u) return;
    const uint kh = qh / 4u;
    const uint d0 = lane * 8u;
    float qv[8], ov[8];
    for (uint i = 0; i < 8u; i++) {
        qv[i] = float(q[t * 4096u + qh * 256u + d0 + i]);
        ov[i] = 0.0f;
    }
    const uint pos = positions[t];
    const uint head_stride = max_seq * 256u;
    const uint kbase = k_base + kh * head_stride;
    const uint vbase = v_base + kh * head_stride;
    const float scale = 1.0f / 16.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (uint k = 0; k <= pos; k++) {
        const uint off = k * 256u + d0;
        float dot = 0.0f;
        for (uint i = 0; i < 8u; i++) dot = fma(qv[i], float(kv[kbase + off + i]), dot);
        dot = simd_sum(dot) * scale;
        const float mn = metal::max(m, dot);
        const float a = metal::exp(m - mn);
        l = l * a + metal::exp(dot - mn);
        for (uint i = 0; i < 8u; i++) ov[i] = ov[i] * a + metal::exp(dot - mn) * float(kv[vbase + off + i]);
        m = mn;
    }
    const float inv = 1.0f / l;
    for (uint i = 0; i < 8u; i++) {
        const uint d = d0 + i;
        const float g = float(gate[t * 4096u + qh * 256u + d]);
        const float sig = 1.0f / (1.0f + metal::exp(-g));
        out[t * 4096u + qh * 256u + d] = bfloat(ov[i] * inv * sig);
    }
}

// SiLU(gate) * up
kernel void silu_mul(
    device bfloat* gate [[buffer(0)]],
    device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_grid]]) {
    for (uint i = tid; i < total; i += tpg) {
        const float g = float(gate[i]);
        const float u = float(up[i]);
        const float silu = g / (1.0f + metal::exp(-g));
        out[i] = bfloat(silu * u);
    }
}

// Copy count rows of width from src[src_row0..] into dst[0..count]
kernel void copy_rows(
    device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& src_row0 [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_grid]]) {
    const uint total = count * width;
    for (uint i = tid; i < total; i += tpg) {
        const uint r = i / width;
        const uint d = i % width;
        dst[i] = src[(src_row0 + r) * width + d];
    }
}
