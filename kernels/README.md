# Custom GPU Kernels (Track 1)

Device-side Triton and CUDA C++ kernels for LLM decode, paired with Nsight (`nsys`/`ncu`) profiling and `ptxas`/SASS inspection playbooks.

## Milestone Roadmap

| Milestone | Kernel | Focus | Status |
| :--- | :--- | :--- | :--- |
| **1** | [`rmsnorm_rope/`](rmsnorm_rope/) | Fused QK-RMSNorm + NeoX RoPE (`B = 1..32` decode + DRAM saturation) | Ready for GPU profiling |
| **2** | `decode_gemv/` | Weight-only FP8/INT8 decode GEMV (`float4` coalescing + warp reductions) | Upcoming |
| **3** | `paged_decode/` | Paged KV-cache decode attention (block-table indirection, online softmax, GQA) | Upcoming |

---

## Host-to-Device Mental Model

If you spend most of your time debugging Linux kernels, VMMs, `eBPF` traces, and host `perf` profiles, almost everything on the GPU maps cleanly to something you already know:

| Linux / Host Concept | NVIDIA GPU Equivalent | What Changes in Practice |
| :--- | :--- | :--- |
| CPU thread / `pthread` | CUDA thread (lane in a 32-lane warp) | 32 threads execute in lockstep hardware SIMD (`SIMT`), scheduled at warp granularity |
| CPU core + SMT | Streaming Multiprocessor (`SM`) | Dozens of resident warps per SM hide 400+ cycle HBM latency via zero-cost warp switching |
| 64 B CPU cache line | 128 B L1 line (four 32 B DRAM sectors) | Adjacent threads in a warp must touch contiguous addresses, or you waste DRAM sector bandwidth |
| AVX-512 vector load (`vmovdqu`) | `uint4` / `float4` (`LDG.E.128` in SASS) | One 16-byte instruction per thread replaces eight 16-bit loads (`LDG.E.U16`), cutting instruction issue pressure |
| L1/L2 cache + explicit scratch | `__shared__` memory (`SMEM`) + `__syncthreads()` | Fast per-block SRAM (~100 KB/SM), great for reuse but overkill when a sub-warp can reduce in registers |
| CPU register spill to stack | Local memory (`LDL`/`STL`) reported by `ptxas` | Spills go to HBM-backed local memory; check `nvcc --ptxas-options=-v` after every change |
| `perf` + `eBPF` timeline | Nsight Systems (`nsys`) | Shows host CUDA API launches, kernel gaps, and Python/framework overhead on one timeline |
| `perf stat` / PMU counters | Nsight Compute (`ncu`) | Shows per-kernel DRAM %, SM occupancy, and exact warp stall reasons (`long_scoreboard`, `barrier`) |
| `objdump -d` | `cuobjdump --dump-sass` | Reveals actual machine instructions (`LDG.E.128`, `LDS`, `SHFL`, `BAR.SYNC`) emitted for your SM arch |

---

## Kernel 1: Fused QK-RMSNorm + RoPE

Modern open-weight decoders (such as Qwen3 and Gemma-3) apply per-head RMSNorm to Q/K projections right before applying NeoX half-split rotary embeddings (RoPE). In naive eager PyTorch, that runs 8+ tiny kernels (`cast -> pow -> mean -> rsqrt -> mul -> mul -> slice/cat -> cos/sin mul/add -> cast`), burning multiple HBM round-trips and host launch gaps on every layer.

Fusing them keeps `x` in registers for a single HBM read and a single HBM write.

### Reading Order (Small Milestone Steps)

1. **[`rmsnorm_rope/reference.py`](rmsnorm_rope/reference.py)**: Exact FP32-accumulated PyTorch math (`fused_rmsnorm_rope_ref`) plus `effective_bytes()`, the analytical HBM floor (`read x + write y + read weight + read positions + read fp32 cos/sin`).
2. **[`rmsnorm_rope/triton_kernel.py`](rmsnorm_rope/triton_kernel.py)**: One Triton program per `(token, head)` row. Notice how `BLOCK_HALF` loads both halves in one shot, reduces with `tl.sum`, and writes out without thinking about shared memory banks or warp masks.
3. **[`rmsnorm_rope/cuda_kernel.cuh`](rmsnorm_rope/cuda_kernel.cuh) (`v0` naive)**: Explicit CUDA C++ version of the same 1-block-per-row mapping (`fused_rmsnorm_rope_v0_naive_kernel`). Each thread loads two scalar 16-bit elements (`LDG.E.U16`), reduces `x^2` through `__shared__ float smem[512]` with `__syncthreads()` (`STS`/`LDS`/`BAR.SYNC`), then applies weight and RoPE.
4. **[`rmsnorm_rope/cuda_kernel.cuh`](rmsnorm_rope/cuda_kernel.cuh) (`v1` vectorized + sub-warp)**: Optimized CUDA kernel (`fused_rmsnorm_rope_v1_vec_warp_kernel`) replacing SMEM and barriers with 128-bit loads and register shuffles.

### Design Invariants Inside `v1`

- **Why sub-warps instead of 1 block per head:** At `head_dim = 128`, `half = 64`. With `uint4` (8 × `fp16`/`bf16` = 16 bytes per thread), **8 threads** cover an entire head. Instead of dedicating a full 64-thread CTA and shared memory to one head, `v1` packs 16 heads into a 128-thread CTA (4 warps per block, 4 heads per warp). Each sub-warp reduces across 3 butterfly steps (`offset = 4, 2, 1`) with `__shfl_xor_sync(0xffffffffu, ss, offset)`.
- **Independent Thread Scheduling safety (`sm_70+`):** Never early-`return` tail threads before `__shfl_xor_sync`. In `v1`, invalid tail rows skip the global memory read (`if (valid)`) so they never touch out-of-bounds addresses, keep all 32 lanes alive through the shuffle loop (sub-warp size `4`, `8`, or `16` divides 32, so invalid lanes never mix into a valid row), and only then `if (!valid) return;`.
- **Two regimes (launch-bound vs. DRAM-bound):** At decode batch `B = 1..32` (`n_heads = 32`, `head_dim = 128`), the whole tensor is `17 KB` to `529 KB`, fitting inside GPU L2 cache. Latency in that regime measures launch overhead and SM wave scheduling. Sweeping `M = 1024..16384` pushes the working set past 130 MB (larger than L4, H100, and RTX PRO 6000 L2 caches) so we measure true HBM saturation.
- **Strict-aliasing-safe unpacking:** `PairOps<T>` copies each 32-bit `uint4` lane word into `__half2` / `__nv_bfloat162` via `std::memcpy`, compiling straight to register moves and avoiding local-memory spills.

---

## Provision a GCP GPU VM

Pick any of the three public GPU targets (build scripts auto-detect `sm_89`, `sm_90`, and `sm_120`):

### Option A: Budget Iteration — NVIDIA L4 (`g2-standard-8`, `sm_89`, 300 GB/s)
```bash
gcloud compute instances create llm-bench-l4 \
  --zone=us-central1-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB \
  --boot-disk-type=pd-ssd
```

### Option B: Flagship Blackwell PCIe — RTX PRO 6000 (`g4-standard-48`, `sm_120`, 1,597 GB/s)
*(On GCP G4, the RTX PRO 6000 GPU is integral to `g4-standard-48`.)*
```bash
gcloud compute instances create llm-bench-g4 \
  --zone=us-central1-a \
  --machine-type=g4-standard-48 \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --boot-disk-type=pd-ssd
```

### Option C: Flagship HBM3 — NVIDIA H100 (`a3-highgpu-1g`, `sm_90`, 3,350 GB/s)
```bash
gcloud compute instances create llm-bench-h100 \
  --zone=us-central1-a \
  --machine-type=a3-highgpu-1g \
  --accelerator=type=nvidia-h100-80gb,count=1 \
  --maintenance-policy=TERMINATE \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB \
  --boot-disk-type=pd-ssd
```

On the VM, pull this branch and verify the environment:
```bash
git clone https://github.com/pranavssh/llm-inference-benchmarks.git
cd llm-inference-benchmarks
git checkout track1-kernel1-rmsnorm-rope
cd kernels

pip install -r requirements.txt
make test
```

---

## Hands-On Exercises (Learn by Doing)

### Exercise 1: Verify Memory Safety, `ptxas`, and `SASS` Diff (`v0` vs. `v1`)
Build the standalone CUDA binary, run `compute-sanitizer` on non-aligned batch sizes (`M=3, n_heads=7` forces partial sub-warps), and inspect what `nvcc` actually emitted:

```bash
make ptxas
make sanitize
make sass
```

What to look for:
1. In `ptxas`: confirm `v0` allocates shared memory (`2048 bytes smem`) while `v1` uses `0 bytes smem` and `0 bytes spill stores/loads`.
2. In `sass`: confirm `v0` emits scalar `LDG.E.U16`, `STS`/`LDS`, and `BAR.SYNC`, while `v1` emits 128-bit `LDG.E.128` / `STG.E.128` and warp `SHFL.BFLY`.

### Exercise 2: Decode Latency vs. DRAM Saturation Sweep
Compare PyTorch eager, `torch.compile`, Triton, `cuda_v0`, and `cuda_v1`:

```bash
# Default decode (B=1..32) and saturation (T=1024..16384) sweeps
python3 bench_kernels.py --kernel rmsnorm_rope --dtype bf16

# Cold-L2 DRAM bandwidth check on large batches
python3 bench_kernels.py --kernel rmsnorm_rope --dtype bf16 --mode saturation --flush-l2
```

What to look for:
1. At `B = 1..32`, `eager` loses milliseconds to Python dispatch and 8+ tiny launches; `compile`, `triton`, and `cuda_v1` collapse to a single kernel launch.
2. At `T = 8192..16384` with `--flush-l2`, compare `cuda_v0` vs. `cuda_v1` % of datasheet DRAM peak. Notice how removing `BAR.SYNC` and switching to `LDG.E.128` pushes effective bandwidth toward the hardware ceiling.

### Exercise 3: Nsight Systems Timeline & Nsight Compute Stall Audit
Capture a cross-stack timeline (`nsys`) and per-kernel hardware counters (`ncu`):

```bash
# 1. Cross-stack timeline (OS runtime + CUDA API + kernel gaps)
make nsys

# 2. Roofline, achieved DRAM bandwidth, occupancy, and top warp stalls
#    (If you hit ERR_NVGPUCTRPERM, run with sudo -E PATH="$PATH" make ncu)
make ncu
```

Alternatively, profile the standalone C++ binary directly with zero PyTorch startup overhead:
```bash
ncu --set full --kernel-name-base demangled \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct \
  ./build/rmsnorm_rope_$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ') \
  --m 8192 --heads 32 --head-dim 128 --dtype bf16 --version both --iters 1
```

What to look for:
1. `v0` shows high `smsp__warp_issue_stalled_barrier_per_warp_active.pct` from the tree reduction's `__syncthreads()` loop.
2. `v1` eliminates barrier stalls; its dominant stall shifts to `long_scoreboard` (waiting on HBM/L2 global loads), confirming the kernel is genuinely memory-latency/bandwidth bound.

---

## Results & Profiling Summary (Fill After GPU VM Run)

### Kernel 1 Benchmark (`BF16`, `n_heads=32`, `head_dim=128`)

| GPU | Regime | Impl | Latency (µs) | Speedup vs Eager | Effective BW (GB/s) | % Peak BW |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| *TBD* | Decode (`B=1`) | eager / triton / cuda_v1 | — | — | — | — |
| *TBD* | Decode (`B=32`) | eager / triton / cuda_v1 | — | — | — | — |
| *TBD* | Saturation (`M=8192`, `--flush-l2`) | cuda_v0 / triton / cuda_v1 | — | — | — | — |

### PTXAS & Nsight Compute (`ncu`) Audit (`M=8192`, `head_dim=128`, `BF16`)

| Kernel | Registers / Thread | SMEM (B) | Spills (B) | Achieved Occupancy (%) | Dominant Warp Stall | Key SASS Pattern |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `cuda_v0` (naive) | — | — | — | — | — | `LDG.E.U16` + `LDS`/`STS` + `BAR.SYNC` |
| `cuda_v1` (vec+warp) | — | — | — | — | — | `LDG.E.128` / `STG.E.128` + `SHFL` |

---

## Teardown (Don't Forget!)

```bash
gcloud compute instances delete llm-bench-l4 --zone=us-central1-a --quiet
# or llm-bench-g4 / llm-bench-h100
```
