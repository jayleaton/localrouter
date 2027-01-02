#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void gemm_nt_f32(
    device bfloat* A [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& m_tiles [[buffer(6)]],
    uint tid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint n_tile = tid / m_tiles;
    const uint m_tile = tid % m_tiles;
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    auto tA = mA.slice(0, m_tile * 64);
    auto mWt = mW.slice(0, n_tile * 64);
    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    op.run(tA, mWt, tC);
}
kernel void gemm_nt_bf16(
    device bfloat* A [[buffer(0)]],
    device bfloat* W [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& m_tiles [[buffer(6)]],
    uint tid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint n_tile = tid / m_tiles;
    const uint m_tile = tid % m_tiles;
    auto mA = tensor(A, dextents<int,2>{int(K), int(M)}, array<int,2>{1, int(K)});
    auto mW = tensor(W, dextents<int,2>{int(K), int(N)}, array<int,2>{1, int(K)});
    auto mC = tensor(C, dextents<int,2>{int(N), int(M)}, array<int,2>{1, int(N)});
    auto tA = mA.slice(0, m_tile * 64);
    auto mWt = mW.slice(0, n_tile * 64);
    auto tC = mC.slice(n_tile * 64, m_tile * 64);
    op.run(tA, mWt, tC);
}
