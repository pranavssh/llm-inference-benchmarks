# LLM Inference Benchmarks

Reproducible PyTorch microbenchmarks, vLLM streaming load generators, and Google Cloud GPU VM playbooks accompanying **[The Mathematics Behind LLM Inference](https://pranavssh.in/)** series by Pranav Sharma.

## Repository Layout

| Directory | Series Post | Contents |
| :--- | :--- | :--- |
| [`part-1-single-gpu-math/`](part-1-single-gpu-math/) | [Part 1 — Single-GPU Inference Math](https://pranavssh.in/collections/math/llm-inference-part-1-single-gpu-math/) | Roofline microbenchmark (`roofline_microbench.py`), vLLM TTFT/TPOT/prefix-cache/concurrency suite (`vllm_benchmark_suite.py`), and GCP VM playbook |
| [`kernels/`](kernels/) | Device-Side GPU Kernels (Track 1) | Custom Triton and CUDA LLM decode kernels, `nsys`/`ncu` profiling playbook, and `ptxas`/SASS audits (Kernel 1: Fused QK-RMSNorm + RoPE live; Decode GEMV & Paged KV Decode upcoming) |
| `part-2-multi-gpu-math/` *(Upcoming)* | Part 2 — Multi-GPU Inference Math | Tensor Parallelism & PCIe Gen5 / P2P collective benchmarks |
| `part-3-elastic-serving/` *(Upcoming)* | Part 3 — Elastic GPU Serving & Cold-Start Economics | Cold-start & snapshot-resume I/O benchmarks |

## Quickstart

```bash
git clone https://github.com/pranavssh/llm-inference-benchmarks.git
cd llm-inference-benchmarks/part-1-single-gpu-math

python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

See [`part-1-single-gpu-math/README.md`](part-1-single-gpu-math/README.md) for copy-pasteable GCP GPU VM provisioning (`L4`, `G4 / RTX PRO 6000 Blackwell`, `H100`) and full experiment commands.

## License

[MIT](LICENSE)
