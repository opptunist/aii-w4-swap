# aii-w4-swap

**4-Bit Hadamard-SVDQuant Linear Kernels, Triton `W4 -> FP8` Dispatch, and Zero-Repack SQLite LoRA Hot-Swapping for Diffusion Transformers (Wan 2.2 / DiT / ComfyUI).**

By [Aswin V (@opptunist)](https://github.com/opptunist) · Apache-2.0 License

---

## Why This Exists

Serving multi-LoRA Diffusion Transformers wastes VRAM on FP16/BF16 weights and stalls when re-packing quantized base weights on every LoRA switch. `aii-w4-swap` separates the static quantized base from dynamically swappable low-rank adapters:

1. **`FastHadamardSVDQuantW4Linear` (`aii_w4_swap/quant.py`):** Packs residual weights into signed 4-bit nibbles in `H_64` Hadamard coordinates alongside a low-rank SVD branch `(u_r, v_r)` and pre-transposed hot-swap slots `(lora_u, lora_v)`.
2. **Column-Major `FP8 _scaled_mm` Triton Dispatch:** Unpacks `uint8` 4-bit nibbles directly into a column-major `torch.float8_e4m3fn` scratchpad for `torch._scaled_mm` on Ada/Blackwell (`sm_89+`), with automatic `associative_dequant` fallback on Turing (`sm_75`) and CPU.
3. **`SparseSQLiteLoRASwap` + ComfyUI Custom Nodes (`aii_w4_swap/lora_bank.py`, `comfyui_wan22_w4swap/`):** Indexes Diffusers/PEFT and Kohya `.safetensors` LoRA weights (`alpha / rank` scaling) into a compact SQLite factor bank and hot-swaps or dual-blends adapters (`ZipLoRA-Ortho`) without repacking quantized weights.

---

## Measured Telemetry & Honest Limits

| Benchmark / Check | Hardware | Measured Result |
| :--- | :--- | :--- |
| DiT Weight Compression (`3840->3840`, `3840->10240`) | Kaggle T4 / ZeroGPU Blackwell | **`3.54x–3.61x`** compression, **`19.74–19.76 dB`** SNR (`rel_err = 0.107–0.114`) |
| Large-Batch GEMM `M=4096` (`3840->3840`) | HF PRO ZeroGPU Blackwell MIG (`CC 12.0`) | **`1.09x`** vs BF16 (`0.792 ms` vs `0.863 ms`) via `triton_w4_fp8_rowwise` |
| Large-Batch GEMM `M=4096` (`3840->10240`) | HF PRO ZeroGPU Blackwell MIG (`CC 12.0`) | **`1.13x`** vs BF16 (`1.675 ms` vs `1.890 ms`) via `triton_w4_fp8_rowwise` |
| Small-Batch Decode `M=64` (`3840->10240`) | HF PRO ZeroGPU Blackwell MIG (`CC 12.0`) | **`0.48x`** vs BF16 (`0.240 ms` vs `0.114 ms`) — documented Python wrapper overhead |
| Turing Fallback GEMM `M=4096` | Kaggle Tesla T4 (`CC 7.5`) | **`0.57x–0.77x`** vs FP16 via `associative_dequant` (no native FP8 Tensor Cores) |
| `1,000`-Adapter SQLite Bank | Kaggle T4 / CPU | **`160.0 KB`** total SQLite file size |
| `240`-Layer Dynamic Hot-Swap | Blackwell MIG / Kaggle Tesla T4 | **`23.27 ms`** (Blackwell) · **`66.43 ms`** (T4) · **`0.54 ms`** single-layer `.safetensors` swap |

---

## Repository Layout

```text
aii-w4-swap/
├── aii_w4_swap/
│   ├── __init__.py
│   ├── quant.py              # H_64 Hadamard-SVDQuant W4 packing + Triton FP8 / dequant dispatch
│   ├── lora_bank.py          # SQLite factor bank, .safetensors parser, ZipLoRA-Ortho merging
│   └── comfy_bridge.py       # PyTorch/ComfyUI ModelPatcher adapter bridge
├── comfyui_wan22_w4swap/
│   ├── __init__.py           # ComfyUI node registrations
│   ├── nodes.py              # Quantize, SQLite Hot-Swap, Dual-LoRA ZipLoRA nodes
│   ├── convert_loras_to_sqlite.py
│   └── workflow_wan22_28b_24gb.json
├── tests/
│   └── test_core_cpu.py      # End-to-end CPU unit + ComfyUI node + safetensors parsing suite
├── notebooks/
│   └── aii_w4_swap_l4_pro_verify.ipynb  # Reproducible GPU verification notebook (Colab L4 / Kaggle T4)
├── .github/workflows/ci.yml  # GitHub Actions CPU CI
└── pyproject.toml
```

---

## Quickstart

```bash
# 1. Run standalone CPU unit & ComfyUI node tests (requires PyTorch)
pip install torch safetensors
PYTHONPATH=. python tests/test_core_cpu.py

# 2. Convert a Diffusers / Kohya .safetensors LoRA folder into a SQLite factor bank
python comfyui_wan22_w4swap/convert_loras_to_sqlite.py \
  --input-dir ./my_loras \
  --output-db ./wan22_lora_bank.sqlite \
  --rank 16
```

Copy `comfyui_wan22_w4swap/` alongside `aii_w4_swap/` into `ComfyUI/custom_nodes/` to load `AiiW4FP8ModelCompressor`, `AiiWan22W4Loader`, `AiiTritonScaledMM`, and `AiiSQLiteLoRASwapper` inside ComfyUI.
