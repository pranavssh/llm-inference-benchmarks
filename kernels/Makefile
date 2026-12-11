PYTHON ?= python3
NVCC ?= nvcc

DETECTED_CAP := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
ARCH ?= $(if $(DETECTED_CAP),sm_$(DETECTED_CAP),sm_89)

BUILD_DIR := build
BIN := $(BUILD_DIR)/rmsnorm_rope_$(ARCH)
NVCC_FLAGS := -O3 -lineinfo -std=c++17 -arch=$(ARCH) --ptxas-options=-v

.PHONY: all build ptxas sass sanitize test bench nsys ncu clean help

all: build

help:
	@echo "Targets (ARCH=$(ARCH), override with make ARCH=sm_90 or ARCH=sm_120):"
	@echo "  build     Build standalone CUDA binary ($(BIN)) with --ptxas-options=-v"
	@echo "  ptxas     Force rebuild and display register, smem, and spill report"
	@echo "  sass      Dump SASS and summarize v0 vs v1 load/store/sync/shuffle counts"
	@echo "  sanitize  Run compute-sanitizer memcheck and synccheck on non-aligned shapes"
	@echo "  test      Run pytest verification suite"
	@echo "  bench     Run full PyTorch/Triton/CUDA benchmark sweep"
	@echo "  nsys      Capture cross-stack OS + CUDA timeline via Nsight Systems"
	@echo "  ncu       Capture Nsight Compute roofline, DRAM, occupancy, and warp stalls"
	@echo "  clean     Remove $(BUILD_DIR)/"

build: $(BIN)

$(BIN): rmsnorm_rope/standalone.cu rmsnorm_rope/cuda_kernel.cuh
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

ptxas:
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) rmsnorm_rope/standalone.cu -o $(BIN)

sass: $(BIN)
	cuobjdump --dump-sass $(BIN) > $(BUILD_DIR)/rmsnorm_rope_$(ARCH).sass
	@$(PYTHON) -c 'import re, pathlib; text = pathlib.Path("$(BUILD_DIR)/rmsnorm_rope_$(ARCH).sass").read_text(); blocks = re.split(r"(?=Function : )", text); ops = ["LDG.E.128", "LDG.E.U16", "LDG.E.16", "STG.E.128", "LDS", "STS", "BAR.SYNC", "SHFL"]; print("SASS Instruction Summary:"); [print("  " + b.splitlines()[0] + " -> " + ", ".join(f"{op}={len(re.findall(re.escape(op), b))}" for op in ops if re.search(re.escape(op), b))) for b in blocks if "fused_rmsnorm_rope" in b]'
	@echo "--- First 40 matching load/store/sync/shuffle lines ---"
	@grep -E "LDG\.E\.128|LDG\.E\.U?16|STG\.E\.128|LDS|STS|SHFL|BAR" $(BUILD_DIR)/rmsnorm_rope_$(ARCH).sass | head -n 40

sanitize: $(BIN)
	compute-sanitizer --tool memcheck ./$(BIN) --m 3 --heads 7 --head-dim 128 --dtype bf16 --iters 5
	compute-sanitizer --tool synccheck ./$(BIN) --m 3 --heads 7 --head-dim 128 --dtype bf16 --iters 5

test:
	pytest -v

bench:
	$(PYTHON) bench_kernels.py --kernel rmsnorm_rope --dtype bf16

nsys:
	@mkdir -p $(BUILD_DIR)
	nsys profile --trace=cuda,nvtx,osrt --sample=none --force-overwrite=true \
		-o $(BUILD_DIR)/rmsnorm_rope_timeline \
		$(PYTHON) bench_kernels.py --kernel rmsnorm_rope --dtype bf16 --mode decode --iters 20

# Note: if ncu fails with ERR_NVGPUCTRPERM, re-run with sudo or configure NVreg_RestrictProfilingToAdminUsers=0.
ncu:
	@mkdir -p $(BUILD_DIR)
	ncu --set full --target-processes all --kernel-name-base demangled \
		--metrics dram__bytes_read.sum,dram__bytes_write.sum,smsp__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct \
		-f -o $(BUILD_DIR)/rmsnorm_rope_profile \
		$(PYTHON) bench_kernels.py --kernel rmsnorm_rope --dtype bf16 --mode saturation --once --impl all

clean:
	rm -rf $(BUILD_DIR)
