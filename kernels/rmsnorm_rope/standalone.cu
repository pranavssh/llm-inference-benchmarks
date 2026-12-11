#include "cuda_kernel.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                         \
    do {                                                                                         \
        cudaError_t err__ = (call);                                                              \
        if (err__ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                \
                         cudaGetErrorString(err__));                                             \
            std::exit(EXIT_FAILURE);                                                             \
        }                                                                                        \
    } while (0)

namespace {

inline float host_to_float(__half h) {
    return __half2float(h);
}

inline __half host_from_float_fp16(float f) {
    return __float2half(f);
}

inline float host_to_float(__nv_bfloat16 b) {
    uint16_t raw = 0;
    std::memcpy(&raw, &b, sizeof(raw));
    uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline __nv_bfloat16 host_from_float_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    uint16_t raw = static_cast<uint16_t>(bits >> 16);
    __nv_bfloat16 out;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
}

template <typename T>
inline T host_from_float(float f);

template <>
inline __half host_from_float<__half>(float f) {
    return host_from_float_fp16(f);
}

template <>
inline __nv_bfloat16 host_from_float<__nv_bfloat16>(float f) {
    return host_from_float_bf16(f);
}

struct Options {
    int64_t m = 32;
    int n_heads = 32;
    int head_dim = 128;
    std::string dtype = "bf16";
    std::string version = "both";
    int iters = 100;
    int warmup = -1;
    float eps = 1e-6f;
};

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (arg == "--m") {
            opt.m = std::stoll(next_val("--m"));
        } else if (arg == "--heads") {
            opt.n_heads = std::stoi(next_val("--heads"));
        } else if (arg == "--head-dim") {
            opt.head_dim = std::stoi(next_val("--head-dim"));
        } else if (arg == "--dtype") {
            opt.dtype = next_val("--dtype");
        } else if (arg == "--version") {
            opt.version = next_val("--version");
        } else if (arg == "--iters") {
            opt.iters = std::stoi(next_val("--iters"));
        } else if (arg == "--warmup") {
            opt.warmup = std::stoi(next_val("--warmup"));
        } else if (arg == "--eps") {
            opt.eps = std::stof(next_val("--eps"));
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            std::exit(EXIT_FAILURE);
        }
    }
    if (opt.warmup < 0) {
        opt.warmup = (opt.iters == 1) ? 0 : 20;
    }
    if (opt.m <= 0 || opt.n_heads <= 0 || opt.head_dim <= 0 || (opt.head_dim % 2) != 0 || opt.iters <= 0) {
        std::fprintf(stderr, "Expected positive --m, --heads, --iters, and positive even --head-dim\n");
        std::exit(EXIT_FAILURE);
    }
    if (opt.version != "v0" && opt.version != "v1" && opt.version != "both") {
        std::fprintf(stderr, "Unsupported --version %s (expected v0, v1, or both)\n", opt.version.c_str());
        std::exit(EXIT_FAILURE);
    }
    return opt;
}

template <typename T>
double benchmark_kernel(
    bool use_v1,
    const T* d_x,
    const T* d_w,
    const float* d_cos,
    const float* d_sin,
    const int64_t* d_pos,
    T* d_y,
    const Options& opt
) {
    auto launch = [&]() {
        if (use_v1) {
            CUDA_CHECK(launch_fused_rmsnorm_rope_v1<T>(
                d_x, d_w, d_cos, d_sin, d_pos, d_y,
                opt.m, opt.n_heads, opt.head_dim, opt.eps, nullptr
            ));
        } else {
            CUDA_CHECK(launch_fused_rmsnorm_rope_v0<T>(
                d_x, d_w, d_cos, d_sin, d_pos, d_y,
                opt.m, opt.n_heads, opt.head_dim, opt.eps, nullptr
            ));
        }
    };

    for (int i = 0; i < opt.warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times_ms(opt.iters, 0.0f);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < opt.iters; ++i) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times_ms[i], start, stop));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(times_ms.begin(), times_ms.end());
    return static_cast<double>(times_ms[times_ms.size() / 2]);
}

template <typename T>
int run_dtype(const Options& opt, float tol) {
    const int64_t max_seq_len = 8192;
    const int half = opt.head_dim / 2;
    const int64_t total_elems = opt.m * static_cast<int64_t>(opt.n_heads) * opt.head_dim;

    std::vector<T> h_x(total_elems);
    std::vector<T> h_w(opt.head_dim);
    std::vector<float> h_cos(max_seq_len * half);
    std::vector<float> h_sin(max_seq_len * half);
    std::vector<int64_t> h_pos(opt.m);
    std::vector<float> h_ref(total_elems);
    std::vector<T> h_out(total_elems);

    for (int64_t i = 0; i < total_elems; ++i) {
        float val = std::sin(0.013f * static_cast<float>((i % 997) - 498));
        h_x[i] = host_from_float<T>(val);
    }
    for (int i = 0; i < opt.head_dim; ++i) {
        float val = 0.8f + 0.4f * std::cos(0.07f * static_cast<float>(i));
        h_w[i] = host_from_float<T>(val);
    }
    for (int64_t p = 0; p < max_seq_len; ++p) {
        for (int j = 0; j < half; ++j) {
            double inv_freq = std::pow(500000.0, -2.0 * j / static_cast<double>(opt.head_dim));
            double angle = static_cast<double>(p) * inv_freq;
            h_cos[p * half + j] = static_cast<float>(std::cos(angle));
            h_sin[p * half + j] = static_cast<float>(std::sin(angle));
        }
    }
    for (int64_t m_idx = 0; m_idx < opt.m; ++m_idx) {
        h_pos[m_idx] = (m_idx * 137 + 19) % max_seq_len;
    }

    // CPU float32 reference
    const int64_t total_rows = opt.m * static_cast<int64_t>(opt.n_heads);
    for (int64_t row = 0; row < total_rows; ++row) {
        const int64_t m_idx = row / opt.n_heads;
        const int64_t pos = h_pos[m_idx];
        const int64_t row_off = row * opt.head_dim;

        double ss = 0.0;
        for (int j = 0; j < opt.head_dim; ++j) {
            float xv = host_to_float(h_x[row_off + j]);
            ss += static_cast<double>(xv) * static_cast<double>(xv);
        }
        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / opt.head_dim) + opt.eps);
        for (int j = 0; j < half; ++j) {
            float n1 = host_to_float(h_x[row_off + j]) * inv_rms * host_to_float(h_w[j]);
            float n2 = host_to_float(h_x[row_off + half + j]) * inv_rms * host_to_float(h_w[half + j]);
            float c = h_cos[pos * half + j];
            float s = h_sin[pos * half + j];
            h_ref[row_off + j] = n1 * c - n2 * s;
            h_ref[row_off + half + j] = n2 * c + n1 * s;
        }
    }

    T *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr;
    int64_t* d_pos = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, total_elems * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_w, opt.head_dim * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_cos, max_seq_len * half * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sin, max_seq_len * half * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, opt.m * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_y, total_elems * sizeof(T)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), total_elems * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), opt.head_dim * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cos, h_cos.data(), max_seq_len * half * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sin, h_sin.data(), max_seq_len * half * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), opt.m * sizeof(int64_t), cudaMemcpyHostToDevice));

    const double eff_bytes = static_cast<double>(
        2LL * opt.m * opt.n_heads * opt.head_dim * sizeof(T) +
        static_cast<int64_t>(opt.head_dim) * sizeof(T) +
        opt.m * sizeof(int64_t) +
        opt.m * static_cast<int64_t>(opt.head_dim) * sizeof(float)
    );

    auto check_output = [&](const char* label, double ms) -> bool {
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, total_elems * sizeof(T), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int64_t i = 0; i < total_elems; ++i) {
            float diff = std::fabs(host_to_float(h_out[i]) - h_ref[i]);
            if (diff > max_err) {
                max_err = diff;
            }
        }
        double us = ms * 1000.0;
        double bw_gbs = (eff_bytes / (ms * 1e-3)) / 1e9;
        bool ok = (max_err <= tol);
        std::printf(
            "%-6s | median=%8.3f us | eff_bw=%7.1f GB/s | max_abs_err=%.6f | %s\n",
            label, us, bw_gbs, max_err, ok ? "PASS" : "FAIL"
        );
        return ok;
    };

    bool all_ok = true;
    double v0_ms = 0.0;
    double v1_ms = 0.0;

    if (opt.version == "v0" || opt.version == "both") {
        CUDA_CHECK(cudaMemset(d_y, 0, total_elems * sizeof(T)));
        v0_ms = benchmark_kernel<T>(false, d_x, d_w, d_cos, d_sin, d_pos, d_y, opt);
        all_ok &= check_output("v0", v0_ms);
    }
    if (opt.version == "v1" || opt.version == "both") {
        CUDA_CHECK(cudaMemset(d_y, 0, total_elems * sizeof(T)));
        v1_ms = benchmark_kernel<T>(true, d_x, d_w, d_cos, d_sin, d_pos, d_y, opt);
        all_ok &= check_output("v1", v1_ms);
    }
    if (opt.version == "both" && v1_ms > 0.0) {
        std::printf("Speedup (v0 / v1): %.2fx\n", v0_ms / v1_ms);
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_cos));
    CUDA_CHECK(cudaFree(d_sin));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_y));

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf(
        "GPU: %s (sm_%d%d) | M=%lld, n_heads=%d, head_dim=%d, dtype=%s, iters=%d\n",
        prop.name,
        prop.major,
        prop.minor,
        static_cast<long long>(opt.m),
        opt.n_heads,
        opt.head_dim,
        opt.dtype.c_str(),
        opt.iters
    );

    if (opt.dtype == "bf16") {
        return run_dtype<__nv_bfloat16>(opt, 2e-2f);
    }
    if (opt.dtype == "fp16") {
        return run_dtype<__half>(opt, 2e-3f);
    }
    std::fprintf(stderr, "Unsupported --dtype %s (expected bf16 or fp16)\n", opt.dtype.c_str());
    return EXIT_FAILURE;
}
