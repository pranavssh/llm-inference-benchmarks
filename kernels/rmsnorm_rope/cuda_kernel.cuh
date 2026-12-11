#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

// Pure CUDA C++ kernels for Fused QK-RMSNorm + NeoX Half-Split RoPE.
// Shared identically between the PyTorch pybind11 extension and standalone.cu.
//
// Two-stage learn-by-doing progression:
//   - v0 (naive):   1 block per (token, head) row, scalar 16-bit loads (LDG.E.U16),
//                   shared-memory tree reduction + __syncthreads() (LDS/STS/BAR.SYNC).
//   - v1 (vec+warp): 128-bit vectorized loads/stores (uint4/float4 -> LDG.E.128 / STG.E.128),
//                   sub-warp butterfly reduction (__shfl_xor_sync), zero shared memory.

template <typename T>
__device__ __forceinline__ float to_float(T val);

template <>
__device__ __forceinline__ float to_float<__half>(__half val) {
    return __half2float(val);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

template <typename T>
__device__ __forceinline__ T from_float(float val);

template <>
__device__ __forceinline__ __half from_float<__half>(float val) {
    return __float2half_rn(val);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float val) {
    return __float2bfloat16(val);
}

// Strict-aliasing-safe packed pair conversions using std::memcpy (compiles to
// register moves in SASS, avoiding local memory stack spills).
template <typename T>
struct PairOps;

template <>
struct PairOps<__half> {
    __device__ __forceinline__ static float2 unpack(uint32_t packed) {
        __half2 h2;
        static_assert(sizeof(h2) == sizeof(packed), "Expected 32-bit __half2");
        std::memcpy(&h2, &packed, sizeof(packed));
        return __half22float2(h2);
    }

    __device__ __forceinline__ static uint32_t pack(float a, float b) {
        __half2 h2 = __floats2half2_rn(a, b);
        uint32_t packed = 0;
        std::memcpy(&packed, &h2, sizeof(packed));
        return packed;
    }
};

template <>
struct PairOps<__nv_bfloat16> {
    __device__ __forceinline__ static float2 unpack(uint32_t packed) {
        __nv_bfloat162 b2;
        static_assert(sizeof(b2) == sizeof(packed), "Expected 32-bit __nv_bfloat162");
        std::memcpy(&b2, &packed, sizeof(packed));
        return __bfloat1622float2(b2);
    }

    __device__ __forceinline__ static uint32_t pack(float a, float b) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
        uint32_t packed = 0;
        std::memcpy(&packed, &b2, sizeof(packed));
        return packed;
    }
};

template <typename T>
__device__ __forceinline__ void apply_norm_rope_pair(
    float2 x1_pair,
    float2 x2_pair,
    uint32_t w1_packed,
    uint32_t w2_packed,
    float c0,
    float c1,
    float s0,
    float s1,
    float inv_rms,
    uint32_t& y1_packed,
    uint32_t& y2_packed
) {
    const float2 w1 = PairOps<T>::unpack(w1_packed);
    const float2 w2 = PairOps<T>::unpack(w2_packed);

    const float n1_a = x1_pair.x * inv_rms * w1.x;
    const float n1_b = x1_pair.y * inv_rms * w1.y;
    const float n2_a = x2_pair.x * inv_rms * w2.x;
    const float n2_b = x2_pair.y * inv_rms * w2.y;

    const float r1_a = n1_a * c0 - n2_a * s0;
    const float r1_b = n1_b * c1 - n2_b * s1;
    const float r2_a = n2_a * c0 + n1_a * s0;
    const float r2_b = n2_b * c1 + n1_b * s1;

    y1_packed = PairOps<T>::pack(r1_a, r1_b);
    y2_packed = PairOps<T>::pack(r2_a, r2_b);
}

// Stage 1 (v0): Scalar global loads + shared-memory tree reduction.
// Maps 1 CTA (thread block) per (token, head) row and blockDim.x = next_pow2(half).
// Expect LDG.E.U16, STS/LDS, and BAR.SYNC instructions in cuobjdump SASS output.
template <typename T>
__global__ void fused_rmsnorm_rope_v0_naive_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int64_t* __restrict__ positions,
    T* __restrict__ y,
    int n_heads,
    int head_dim,
    float eps
) {
    // Supports any even head_dim up to 1024 (half <= 512).
    __shared__ float smem[512];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int half = head_dim >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const bool active = (tid < half);

    const int64_t row_offset = row * static_cast<int64_t>(head_dim);
    const T* x_row = x + row_offset;

    float x1 = 0.0f;
    float x2 = 0.0f;
    if (active) {
        x1 = to_float(x_row[tid]);
        x2 = to_float(x_row[tid + half]);
    }

    // All blockDim.x threads write and participate in __syncthreads() to avoid deadlocks.
    smem[tid] = x1 * x1 + x2 * x2;
    __syncthreads();

    for (int stride = static_cast<int>(blockDim.x) >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    if (!active) {
        return;
    }

    const float inv_rms = rsqrtf(smem[0] / static_cast<float>(head_dim) + eps);
    const int64_t m_idx = row / n_heads;
    const int64_t pos = positions[m_idx];
    const int64_t cs_idx = pos * static_cast<int64_t>(half) + tid;

    const float w1 = to_float(weight[tid]);
    const float w2 = to_float(weight[tid + half]);
    const float c = cos_cache[cs_idx];
    const float s = sin_cache[cs_idx];

    const float n1 = x1 * inv_rms * w1;
    const float n2 = x2 * inv_rms * w2;

    T* y_row = y + row_offset;
    y_row[tid] = from_float<T>(n1 * c - n2 * s);
    y_row[tid + half] = from_float<T>(n2 * c + n1 * s);
}

// Stage 2 (v1): 128-bit vectorized loads/stores + register-only sub-warp butterfly reduction.
// Specialized for HEAD_DIM in {64, 128, 256}:
//   - VEC = 8 elements per uint4 (16 bytes -> LDG.E.128 / STG.E.128)
//   - SUBWARP_SIZE = (HEAD_DIM / 2) / 8 -> {4, 8, 16} lanes per row
//   - 128 threads/block (4 warps) processes {32, 16, 8} rows per CTA with zero SMEM.
template <typename T, int HEAD_DIM>
__global__ void fused_rmsnorm_rope_v1_vec_warp_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const float* __restrict__ cos_cache,
    const float* __restrict__ sin_cache,
    const int64_t* __restrict__ positions,
    T* __restrict__ y,
    int64_t total_rows,
    int n_heads,
    float eps
) {
    constexpr int HALF = HEAD_DIM / 2;
    constexpr int VEC = 8;
    constexpr int SUBWARP_SIZE = HALF / VEC;
    constexpr int BLOCK_THREADS = 128;
    constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / SUBWARP_SIZE;

    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_block = tid / SUBWARP_SIZE;
    const int lane_in_row = tid % SUBWARP_SIZE;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + row_in_block;
    const bool valid = (row < total_rows);

    const int elem_offset = lane_in_row * VEC;
    const int64_t row_offset = row * static_cast<int64_t>(HEAD_DIM);

    uint4 x_lo = make_uint4(0, 0, 0, 0);
    uint4 x_hi = make_uint4(0, 0, 0, 0);
    if (valid) {
        x_lo = *reinterpret_cast<const uint4*>(x + row_offset + elem_offset);
        x_hi = *reinterpret_cast<const uint4*>(x + row_offset + HALF + elem_offset);
    }

    const float2 x1_0 = PairOps<T>::unpack(x_lo.x);
    const float2 x1_1 = PairOps<T>::unpack(x_lo.y);
    const float2 x1_2 = PairOps<T>::unpack(x_lo.z);
    const float2 x1_3 = PairOps<T>::unpack(x_lo.w);

    const float2 x2_0 = PairOps<T>::unpack(x_hi.x);
    const float2 x2_1 = PairOps<T>::unpack(x_hi.y);
    const float2 x2_2 = PairOps<T>::unpack(x_hi.z);
    const float2 x2_3 = PairOps<T>::unpack(x_hi.w);

    float ss = 0.0f;
    ss += x1_0.x * x1_0.x + x1_0.y * x1_0.y + x2_0.x * x2_0.x + x2_0.y * x2_0.y;
    ss += x1_1.x * x1_1.x + x1_1.y * x1_1.y + x2_1.x * x2_1.x + x2_1.y * x2_1.y;
    ss += x1_2.x * x1_2.x + x1_2.y * x1_2.y + x2_2.x * x2_2.x + x2_2.y * x2_2.y;
    ss += x1_3.x * x1_3.x + x1_3.y * x1_3.y + x2_3.x * x2_3.x + x2_3.y * x2_3.y;

    // sm_70+ Independent Thread Scheduling invariant:
    // Keep all 32 lanes alive through __shfl_xor_sync(0xffffffffu, ...) before returning
    // inactive rows. SUBWARP_SIZE divides 32 and valid is uniform across each sub-warp,
    // so invalid lanes never mix into a valid row's reduction.
    #pragma unroll
    for (int offset = SUBWARP_SIZE / 2; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, offset);
    }

    if (!valid) {
        return;
    }

    const float inv_rms = rsqrtf(ss / static_cast<float>(HEAD_DIM) + eps);
    const int64_t m_idx = row / n_heads;
    const int64_t pos = positions[m_idx];
    const int64_t cs_base = pos * static_cast<int64_t>(HALF) + elem_offset;

    const uint4 w_lo = *reinterpret_cast<const uint4*>(weight + elem_offset);
    const uint4 w_hi = *reinterpret_cast<const uint4*>(weight + HALF + elem_offset);

    uint4 out_lo = make_uint4(0, 0, 0, 0);
    uint4 out_hi = make_uint4(0, 0, 0, 0);

    // Process 4 elements at a time so c0/s0 live ranges end before c1/s1 are loaded.
    {
        const float4 c0 = *reinterpret_cast<const float4*>(cos_cache + cs_base);
        const float4 s0 = *reinterpret_cast<const float4*>(sin_cache + cs_base);
        apply_norm_rope_pair<T>(x1_0, x2_0, w_lo.x, w_hi.x, c0.x, c0.y, s0.x, s0.y, inv_rms, out_lo.x, out_hi.x);
        apply_norm_rope_pair<T>(x1_1, x2_1, w_lo.y, w_hi.y, c0.z, c0.w, s0.z, s0.w, inv_rms, out_lo.y, out_hi.y);
    }
    {
        const float4 c1 = *reinterpret_cast<const float4*>(cos_cache + cs_base + 4);
        const float4 s1 = *reinterpret_cast<const float4*>(sin_cache + cs_base + 4);
        apply_norm_rope_pair<T>(x1_2, x2_2, w_lo.z, w_hi.z, c1.x, c1.y, s1.x, s1.y, inv_rms, out_lo.z, out_hi.z);
        apply_norm_rope_pair<T>(x1_3, x2_3, w_lo.w, w_hi.w, c1.z, c1.w, s1.z, s1.w, inv_rms, out_lo.w, out_hi.w);
    }

    *reinterpret_cast<uint4*>(y + row_offset + elem_offset) = out_lo;
    *reinterpret_cast<uint4*>(y + row_offset + HALF + elem_offset) = out_hi;
}

template <typename T>
inline cudaError_t launch_fused_rmsnorm_rope_v0(
    const T* x,
    const T* weight,
    const float* cos_cache,
    const float* sin_cache,
    const int64_t* positions,
    T* y,
    int64_t m,
    int n_heads,
    int head_dim,
    float eps,
    cudaStream_t stream
) {
    if (m <= 0 || n_heads <= 0) {
        return cudaSuccess;
    }
    if (head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 1024) {
        return cudaErrorInvalidValue;
    }

    const int half = head_dim >> 1;
    int block_size = 1;
    while (block_size < half) {
        block_size <<= 1;
    }
    const int64_t total_rows = m * static_cast<int64_t>(n_heads);

    fused_rmsnorm_rope_v0_naive_kernel<T><<<
        dim3(static_cast<unsigned int>(total_rows)),
        dim3(static_cast<unsigned int>(block_size)),
        0,
        stream>>>(x, weight, cos_cache, sin_cache, positions, y, n_heads, head_dim, eps);
    return cudaGetLastError();
}

template <typename T>
inline cudaError_t launch_fused_rmsnorm_rope_v1(
    const T* x,
    const T* weight,
    const float* cos_cache,
    const float* sin_cache,
    const int64_t* positions,
    T* y,
    int64_t m,
    int n_heads,
    int head_dim,
    float eps,
    cudaStream_t stream
) {
    if (m <= 0 || n_heads <= 0) {
        return cudaSuccess;
    }

    constexpr int BLOCK_THREADS = 128;
    const int64_t total_rows = m * static_cast<int64_t>(n_heads);

    switch (head_dim) {
        case 64: {
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / 4;
            const int64_t grid_x = (total_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            fused_rmsnorm_rope_v1_vec_warp_kernel<T, 64><<<
                dim3(static_cast<unsigned int>(grid_x)),
                dim3(BLOCK_THREADS),
                0,
                stream>>>(x, weight, cos_cache, sin_cache, positions, y, total_rows, n_heads, eps);
            return cudaGetLastError();
        }
        case 128: {
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / 8;
            const int64_t grid_x = (total_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            fused_rmsnorm_rope_v1_vec_warp_kernel<T, 128><<<
                dim3(static_cast<unsigned int>(grid_x)),
                dim3(BLOCK_THREADS),
                0,
                stream>>>(x, weight, cos_cache, sin_cache, positions, y, total_rows, n_heads, eps);
            return cudaGetLastError();
        }
        case 256: {
            constexpr int ROWS_PER_BLOCK = BLOCK_THREADS / 16;
            const int64_t grid_x = (total_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
            fused_rmsnorm_rope_v1_vec_warp_kernel<T, 256><<<
                dim3(static_cast<unsigned int>(grid_x)),
                dim3(BLOCK_THREADS),
                0,
                stream>>>(x, weight, cos_cache, sin_cache, positions, y, total_rows, n_heads, eps);
            return cudaGetLastError();
        }
        default:
            return cudaErrorInvalidValue;
    }
}
