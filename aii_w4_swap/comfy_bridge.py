"""Real ComfyUI & PyTorch nodes for Aii Hadamard-SVDQuant W4->FP8 and SQLite Zero-Repack LoRA Swapping."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from .lora_bank import SparseSQLiteLoRASwap
from .quant import (
    FastHadamardSVDQuantW4Linear,
    _supports_fp8_scaled_mm,
    get_fp8_scratch,
    replace_linear_with_w4,
)


def _unwrap_diffusion_model(model) -> Tuple[object, nn.Module]:
    """Clone a ComfyUI ModelPatcher (or accept a raw nn.Module) and return (wrapper, nn.Module)."""
    if hasattr(model, "clone") and hasattr(model, "model"):
        cloned = model.clone()
        diff_model = getattr(cloned.model, "diffusion_model", cloned.model)
        return cloned, diff_model
    if isinstance(model, nn.Module):
        return model, model
    raise TypeError(
        f"Expected ComfyUI MODEL (ModelPatcher) or torch.nn.Module, got {type(model).__name__}."
    )


def _collect_w4_modules(diff_model: nn.Module) -> Dict[str, FastHadamardSVDQuantW4Linear]:
    reg = getattr(diff_model, "_aii_w4_registry", None)
    if isinstance(reg, dict) and isinstance(reg.get("modules"), dict) and reg["modules"]:
        return reg["modules"]
    return {
        name: mod
        for name, mod in diff_model.named_modules()
        if isinstance(mod, FastHadamardSVDQuantW4Linear)
    }


def _infer_device_and_dtype(mod: nn.Module, fallback_device: str = "cuda:0") -> Tuple[torch.device, torch.dtype]:
    for p in mod.parameters():
        dt = p.dtype if p.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        return p.device, dt
    for b in mod.buffers():
        dt = b.dtype if b.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        return b.device, dt
    dev = torch.device(fallback_device if torch.cuda.is_available() else "cpu")
    return dev, (torch.bfloat16 if dev.type == "cuda" else torch.float32)


class AiiW4FP8ModelCompressor:
    """Compress a ComfyUI MODEL or nn.Module to Hadamard-SVDQuant W4 with zero-repack LoRA slots."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "svd_rank": ("INT", {"default": 32, "min": 8, "max": 128, "step": 8}),
                "group_size": ("INT", {"default": 64, "min": 64, "max": 64}),
                "precision": (["auto", "rowwise", "tensorwise", "dequant"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("quantized_model", "telemetry")
    FUNCTION = "compress"
    CATEGORY = "Aii/Quantization"

    def compress(
        self,
        model,
        svd_rank: int = 32,
        group_size: int = 64,
        precision: str = "auto",
    ):
        wrapped, diff_model = _unwrap_diffusion_model(model)
        dev, comp_dtype = _infer_device_and_dtype(diff_model)
        stats = replace_linear_with_w4(
            diff_model,
            rank=svd_rank,
            group=group_size,
            dev=dev,
            compute_dtype=comp_dtype,
        )
        diff_model._aii_w4_registry = stats
        for qmod in stats["modules"].values():
            qmod.fp8_mode = precision

        mb_raw = stats["raw_bytes"] / (1024**2)
        mb_w4 = stats["packed_bytes"] / (1024**2)
        ratio = mb_raw / max(1e-6, mb_w4)
        mean_snr = sum(stats["snrs"]) / max(1, len(stats["snrs"]))
        fp8_ok = _supports_fp8_scaled_mm(dev)
        telem = (
            f"Packed {len(stats['modules'])} layers: {mb_raw:.1f} MB -> {mb_w4:.1f} MB "
            f"({ratio:.2f}x, {mean_snr:.2f} dB SNR, fp8_sm89+={fp8_ok}, mode={precision})"
        )
        return (wrapped, telem)


class AiiWan22W4Loader:
    """Quantize an upstream ComfyUI MODEL (or load a ComfyUI diffusion checkpoint) into W4-FP8."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "svd_rank": ("INT", {"default": 32, "min": 8, "max": 128, "step": 8}),
                "group_size": ("INT", {"default": 64, "min": 64, "max": 64}),
                "precision": (["auto", "rowwise", "tensorwise", "dequant"], {"default": "auto"}),
            },
            "optional": {
                "model": ("MODEL",),
                "model_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_w4_model"
    CATEGORY = "Aii/Wan22"

    def load_w4_model(
        self,
        svd_rank: int = 32,
        group_size: int = 64,
        precision: str = "auto",
        model=None,
        model_path: str = "",
    ):
        if model is None:
            if not model_path:
                raise ValueError(
                    "Connect an upstream MODEL (e.g. UNETLoader) or provide a valid ComfyUI model_path."
                )
            try:
                import comfy.sd  # type: ignore
                import folder_paths  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "Standalone model_path loading requires ComfyUI runtime (comfy.sd). "
                    "Pass an already-loaded MODEL / nn.Module instead."
                ) from exc
            full_path = folder_paths.get_full_path("diffusion_models", model_path) or model_path
            model = comfy.sd.load_diffusion_model(full_path)

        compressor = AiiW4FP8ModelCompressor()
        wrapped, telem = compressor.compress(
            model=model,
            svd_rank=svd_rank,
            group_size=group_size,
            precision=precision,
        )
        print(f"[AiiWan22W4Loader] {telem}")
        return (wrapped,)


class AiiTritonScaledMM:
    """Configure Triton W4->FP8 _scaled_mm dispatch and pre-allocate shared FP8 scratchpad."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "fp8_mode": (["auto", "rowwise", "tensorwise", "dequant"], {"default": "auto"}),
                "preallocate_scratch": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply_triton_kernel"
    CATEGORY = "Aii/Wan22"

    def apply_triton_kernel(
        self,
        model,
        fp8_mode: str = "auto",
        preallocate_scratch: bool = True,
    ):
        wrapped, diff_model = _unwrap_diffusion_model(model)
        modules = _collect_w4_modules(diff_model)
        if not modules:
            raise ValueError(
                "No FastHadamardSVDQuantW4Linear layers found on MODEL. "
                "Run AiiWan22W4Loader or AiiW4FP8ModelCompressor first."
            )

        max_in, max_out = 0, 0
        dev = None
        for mod in modules.values():
            mod.fp8_mode = fp8_mode
            n_groups = int(mod.scales_t.shape[0])
            max_in = max(max_in, n_groups * mod.group)
            max_out = max(max_out, mod.out_features)
            if dev is None:
                dev = mod.u_r.device

        fp8_supported = dev is not None and _supports_fp8_scaled_mm(dev)
        if preallocate_scratch and fp8_supported and fp8_mode != "dequant":
            get_fp8_scratch(max_in, max_out, dev)

        print(
            f"[AiiTritonScaledMM] Configured {len(modules)} W4 layers | "
            f"fp8_mode={fp8_mode} | sm_89+_fp8={fp8_supported}"
        )
        return (wrapped,)


class AiiSQLiteLoRASwapper:
    """Hot-swap LoRA adapters from a real SQLite factor bank without re-packing W4 weights."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "sqlite_registry_path": ("STRING", {"default": "models/loras/aii_lora_bank.db"}),
                "adapter_name": ("STRING", {"default": "none"}),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "secondary_adapter": ("STRING", {"default": "none"}),
                "secondary_strength": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "telemetry_log")
    FUNCTION = "swap_lora"
    CATEGORY = "Aii/Wan22"

    def swap_lora(
        self,
        model,
        sqlite_registry_path: str,
        adapter_name: str,
        strength_model: float = 1.0,
        secondary_adapter: str = "none",
        secondary_strength: float = 0.0,
    ):
        wrapped, diff_model = _unwrap_diffusion_model(model)
        modules = _collect_w4_modules(diff_model)
        if not modules:
            raise ValueError(
                "No FastHadamardSVDQuantW4Linear layers found on MODEL. "
                "Run AiiWan22W4Loader or AiiW4FP8ModelCompressor first."
            )

        bank = SparseSQLiteLoRASwap(sqlite_registry_path)
        try:
            swap_ms, swapped_count = bank.hotswap_from_db(
                modules=modules,
                adapter_name_or_id=adapter_name,
                strength=strength_model,
                secondary_name_or_id=secondary_adapter,
                secondary_strength=secondary_strength,
            )
        finally:
            bank.close()

        telemetry = (
            f"[AiiSQLiteLoRASwapper] adapter='{adapter_name}' (strength={strength_model:.2f}), "
            f"secondary='{secondary_adapter}' (strength={secondary_strength:.2f}) -> "
            f"{swapped_count}/{len(modules)} W4 layers swapped in {swap_ms:.2f} ms"
        )
        print(telemetry)
        return (wrapped, telemetry)


NODE_CLASS_MAPPINGS = {
    "AiiW4FP8ModelCompressor": AiiW4FP8ModelCompressor,
    "AiiWan22W4Loader": AiiWan22W4Loader,
    "AiiTritonScaledMM": AiiTritonScaledMM,
    "AiiSQLiteLoRASwapper": AiiSQLiteLoRASwapper,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AiiW4FP8ModelCompressor": "Aii Hadamard-SVDQuant W4->FP8 Compressor",
    "AiiWan22W4Loader": "Aii Wan 2.2 W4-FP8 Quantizer",
    "AiiTritonScaledMM": "Aii Triton W4-FP8 Kernel Config",
    "AiiSQLiteLoRASwapper": "Aii SQLite Multi-LoRA Hot-Swapper",
}
