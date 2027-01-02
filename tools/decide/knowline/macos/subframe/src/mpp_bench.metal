#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define GEMM_KERNEL(NAME, T, DESC_M, DESC_N, SCOPE, RELAXED) \
kernel void NAME(device T* A [[buffer(0)]], device T* W [[buffer(1)]], device T* C [[buffer(2)]], \
    constant uint& M [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]], \
    constant uint& m_tiles [[buffer(6)]], uint tid [[threadgroup_position_in_grid]]) { \
    constexpr auto desc = matmul2d_descriptor(DESC_M, DESC_N, static_cast<int>(dynamic_extent), false, true, RELAXED); \
    matmul2d<desc, SCOPE> op; \
    const uint n_tile = tid / m_tiles; \
    const uint m_tile = tid % m_tiles; \
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)}); \
    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)}); \
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)}); \
    auto tA = mA.slice(0, m_tile * DESC_M); \
    auto mWt = mW.slice(0, n_tile * DESC_N); \
    auto tC = mC.slice(n_tile * DESC_N, m_tile * DESC_M); \
    op.run(tA, mWt, tC); \
}

GEMM_KERNEL(g_bf16_64x64_sg4, bfloat, 64, 64, execution_simdgroups<4>, false)
GEMM_KERNEL(g_bf16_64x64_sg4_relaxed, bfloat, 64, 64, execution_simdgroups<4>, true)
GEMM_KERNEL(g_bf16_32x32_sg1, bfloat, 32, 32, execution_simdgroup, false)
GEMM_KERNEL(g_bf16_64x32_sg4, bfloat, 64, 32, execution_simdgroups<4>, false)
GEMM_KERNEL(g_bf16_64x64_sg8, bfloat, 64, 64, execution_simdgroups<8>, false)
GEMM_KERNEL(g_bf16_128x64_sg4, bfloat, 128, 64, execution_simdgroups<4>, false)
GEMM_KERNEL(g_bf16_128x128_sg4, bfloat, 128, 128, execution_simdgroups<4>, false)
GEMM_KERNEL(g_fp16_64x64_sg4, half, 64, 64, execution_simdgroups<4>, false)
GEMM_KERNEL(g_fp32_64x64_sg4, float, 64, 64, execution_simdgroups<4>, false)
