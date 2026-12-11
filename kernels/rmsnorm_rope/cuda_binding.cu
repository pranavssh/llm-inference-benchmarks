#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

#include "cuda_kernel.cuh"

namespace {

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
}

void validate_common_inputs(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& cos_cache,
    const torch::Tensor& sin_cache,
    const torch::Tensor& positions
) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(
        weight.is_cuda() && cos_cache.is_cuda() && sin_cache.is_cuda() && positions.is_cuda(),
        "weight, cos_cache, sin_cache, and positions must be CUDA tensors"
    );
    TORCH_CHECK(
        x.device() == weight.device() && x.device() == cos_cache.device() &&
            x.device() == sin_cache.device() && x.device() == positions.device(),
        "All inputs must reside on the same CUDA device"
    );
    TORCH_CHECK(
        x.is_contiguous() && weight.is_contiguous() && cos_cache.is_contiguous() &&
            sin_cache.is_contiguous() && positions.is_contiguous(),
        "All inputs must be contiguous"
    );
    TORCH_CHECK(x.dim() == 3, "x must have shape [M, n_heads, head_dim]");

    const int64_t m = x.size(0);
    const int64_t head_dim = x.size(2);
    TORCH_CHECK(head_dim > 0 && (head_dim % 2) == 0, "head_dim must be positive and even");
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat16 || x.scalar_type() == torch::kBFloat16,
        "x must have dtype float16 or bfloat16"
    );
    TORCH_CHECK(
        weight.dim() == 1 && weight.size(0) == head_dim && weight.scalar_type() == x.scalar_type(),
        "weight must have shape [head_dim] and match x dtype"
    );

    const int64_t half = head_dim / 2;
    TORCH_CHECK(
        cos_cache.dim() == 2 && cos_cache.size(1) == half &&
            cos_cache.scalar_type() == torch::kFloat32,
        "cos_cache must be float32 with shape [max_seq_len, head_dim // 2]"
    );
    TORCH_CHECK(
        sin_cache.sizes() == cos_cache.sizes() && sin_cache.scalar_type() == torch::kFloat32,
        "sin_cache must be float32 with same shape as cos_cache"
    );
    TORCH_CHECK(
        positions.dim() == 1 && positions.size(0) == m && positions.scalar_type() == torch::kInt64,
        "positions must be int64 with shape [M]"
    );
}

}  // namespace

torch::Tensor fused_rmsnorm_rope_v0(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& cos_cache,
    const torch::Tensor& sin_cache,
    const torch::Tensor& positions,
    double eps
) {
    validate_common_inputs(x, weight, cos_cache, sin_cache, positions);

    const int64_t m = x.size(0);
    const int64_t n_heads = x.size(1);
    const int64_t head_dim = x.size(2);
    TORCH_CHECK(head_dim <= 1024, "fused_rmsnorm_rope_v0 supports head_dim <= 1024");

    at::cuda::CUDAGuard device_guard(x.device());
    if (m == 0 || n_heads == 0) {
        return torch::empty_like(x);
    }

    auto y = torch::empty_like(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaSuccess;

    if (x.scalar_type() == torch::kFloat16) {
        err = launch_fused_rmsnorm_rope_v0<__half>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
            m,
            static_cast<int>(n_heads),
            static_cast<int>(head_dim),
            static_cast<float>(eps),
            stream
        );
    } else {
        err = launch_fused_rmsnorm_rope_v0<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            m,
            static_cast<int>(n_heads),
            static_cast<int>(head_dim),
            static_cast<float>(eps),
            stream
        );
    }

    TORCH_CHECK(err == cudaSuccess, "fused_rmsnorm_rope_v0 launch failed: ", cudaGetErrorString(err));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor fused_rmsnorm_rope_v1(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& cos_cache,
    const torch::Tensor& sin_cache,
    const torch::Tensor& positions,
    double eps
) {
    validate_common_inputs(x, weight, cos_cache, sin_cache, positions);

    const int64_t m = x.size(0);
    const int64_t n_heads = x.size(1);
    const int64_t head_dim = x.size(2);
    TORCH_CHECK(
        head_dim == 64 || head_dim == 128 || head_dim == 256,
        "fused_rmsnorm_rope_v1 supports head_dim in {64, 128, 256}"
    );

    at::cuda::CUDAGuard device_guard(x.device());
    if (m == 0 || n_heads == 0) {
        return torch::empty_like(x);
    }

    TORCH_CHECK(
        is_aligned_16(x.data_ptr()) && is_aligned_16(weight.data_ptr()) &&
            is_aligned_16(cos_cache.data_ptr()) && is_aligned_16(sin_cache.data_ptr()),
        "x, weight, cos_cache, and sin_cache must be 16-byte aligned for 128-bit vector loads"
    );

    auto y = torch::empty_like(x);
    TORCH_CHECK(is_aligned_16(y.data_ptr()), "output tensor must be 16-byte aligned");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaSuccess;

    if (x.scalar_type() == torch::kFloat16) {
        err = launch_fused_rmsnorm_rope_v1<__half>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<__half*>(y.data_ptr<at::Half>()),
            m,
            static_cast<int>(n_heads),
            static_cast<int>(head_dim),
            static_cast<float>(eps),
            stream
        );
    } else {
        err = launch_fused_rmsnorm_rope_v1<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
            cos_cache.data_ptr<float>(),
            sin_cache.data_ptr<float>(),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            m,
            static_cast<int>(n_heads),
            static_cast<int>(head_dim),
            static_cast<float>(eps),
            stream
        );
    }

    TORCH_CHECK(err == cudaSuccess, "fused_rmsnorm_rope_v1 launch failed: ", cudaGetErrorString(err));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_rmsnorm_rope_v0",
        &fused_rmsnorm_rope_v0,
        "Fused QK-RMSNorm + RoPE (CUDA v0 naive shared-memory)"
    );
    m.def(
        "fused_rmsnorm_rope_v1",
        &fused_rmsnorm_rope_v1,
        "Fused QK-RMSNorm + RoPE (CUDA v1 128-bit vectorized + sub-warp shuffle)"
    );
}
