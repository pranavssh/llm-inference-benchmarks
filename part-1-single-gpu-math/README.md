# GCP Benchmark Playbook — Part 1 (Single-GPU Inference Math)

Copy-pasteable commands to reproduce the empirical benchmarks in **[Part 1 — Single-GPU Inference Math](https://pranavssh.in/collections/math/llm-inference-part-1-single-gpu-math/)**.

---

## 0. Provision a GCP GPU VM

### Option A: NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `g4-standard-48`)
*(On GCP G4, the RTX PRO 6000 GPU is integral to `g4-standard-48` — no separate `--accelerator` flag needed.)*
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

### Option B: Budget — NVIDIA L4 (24 GB GDDR6, `g2-standard-8`)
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

### Option C: Flagship HBM3 — NVIDIA H100 SXM5 (80 GB, `a3-highgpu-1g`)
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

SSH into the VM, clone this repository, and install dependencies:
```bash
gcloud compute ssh llm-bench-g4 --zone=us-central1-a
python3 -m venv ~/bench-venv && source ~/bench-venv/bin/activate

git clone https://github.com/pranavssh/llm-inference-benchmarks.git
cd llm-inference-benchmarks/part-1-single-gpu-math
pip install --upgrade pip
pip install -r requirements.txt

# Required for gated meta-llama/Llama-3.1-8B-Instruct
# (Alternatively, pass `--model NousResearch/Meta-Llama-3.1-8B-Instruct` to use an ungated mirror)
huggingface-cli login
```

---

## Experiment 1: Empirical Roofline (Benchmark #1)

Measures sustained VRAM bandwidth ($B_{\text{mem}}$) via L2-busting device-to-device copy, dense BF16 GEMM peak ($F_{\text{peak}}$), empirical ridge point ($I^*$), and optionally a Llama-3.1-8B SwiGLU linear-layer token sweep ($T = 1 \dots 4096$):

```bash
python3 roofline_microbench.py --dtype bf16
# Optional: also print the Llama-3.1-8B GEMM/GEMV sweep (T = 1..4096)
python3 roofline_microbench.py --dtype bf16 --sweep
```

---

## Experiment 2a: Single-Request TTFT & TPOT vs. Theoretical Floor (Benchmark #2)

Measures median Time To First Token (TTFT), Time Per Output Token (TPOT), effective MFU, and effective memory bandwidth utilization across prompt lengths $S_p \in \{512, 2048, 4096\}$.

Start vLLM in **Terminal 1** (default CUDA Graphs ON, chunked prefill ON):
```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

In **Terminal 2**, run Experiment 2a (`--gpu g4`, `l4`, or `h100`):
```bash
python3 vllm_benchmark_suite.py --exp 2a --gpu g4 --num-requests 10 --output-len 256
```

---

## Experiment 3: Prefix Caching & Block Size (Benchmark #3)

Compares TTFT, prefix-cache hit rate, and KV-cache VRAM utilization across shared 2,048-token prefixes with prefix caching OFF vs. ON and block sizes $P \in \{16, 32\}$.

Run three server configs in **Terminal 1** and collect each Markdown summary row from **Terminal 2**:

```bash
# Config 1: Prefix Cache OFF (P=16)
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 8192 \
  --no-enable-prefix-caching --block-size 16 --port 8000
# Terminal 2:
python3 vllm_benchmark_suite.py --exp 3 --concurrency 8 --num-requests 32 \
  --label "Prefix Cache **OFF** (\`P=16\`)"

# Config 2: Prefix Cache ON (P=16)
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 8192 \
  --enable-prefix-caching --block-size 16 --port 8000
# Terminal 2:
python3 vllm_benchmark_suite.py --exp 3 --concurrency 8 --num-requests 32 \
  --label "Prefix Cache **ON** (\`P=16\`)"

# Config 3: Prefix Cache ON (P=32)
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 8192 \
  --enable-prefix-caching --block-size 32 --port 8000
# Terminal 2:
python3 vllm_benchmark_suite.py --exp 3 --concurrency 8 --num-requests 32 \
  --label "Prefix Cache **ON** (\`P=32\`)"
```

---

## Experiments 2b & 4: Concurrency Sweep, Goodput & CUDA Graph Tax (Benchmark #4)

Measures the $B = 1$ CUDA Graph kernel-launch tax (`--enforce-eager` vs. CUDA Graphs ON) and sweeps concurrency from $1$ to $128$ against interactive tail-latency SLAs (`p99 TTFT <= 500 ms`, `p99 TPOT <= 30 ms`).

### Part A — Eager Mode Baseline (`--enforce-eager`)
```bash
# Terminal 1:
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 8192 \
  --enforce-eager --port 8000

# Terminal 2:
python3 vllm_benchmark_suite.py --exp 4 --concurrencies 1 --prompt-len 1024 --output-len 256 \
  --label "1 (\`--enforce-eager\`)"
```

### Part B — CUDA Graphs ON Concurrency Sweep (`1, 4, 16, 32, 64, 128`)
```bash
# Terminal 1 (CUDA Graphs ON by default):
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --port 8000

# Terminal 2:
python3 vllm_benchmark_suite.py --exp 4 --concurrencies 1,4,16,32,64,128 \
  --prompt-len 1024 --output-len 256 --sla-ttft-ms 500 --sla-tpot-ms 30
```

*(Optional)* Capture a Nsight Systems trace to visualize host-side kernel-launch bubbles without CUDA Graphs:
```bash
nsys profile -o decode_eager --trace=cuda,nvtx --sample=none \
  vllm bench latency --model meta-llama/Llama-3.1-8B-Instruct --batch-size 1 \
  --input-len 128 --output-len 32 --enforce-eager
```

---

## Teardown (Don't Forget!)
```bash
gcloud compute instances delete llm-bench-g4 --zone=us-central1-a --quiet
```
