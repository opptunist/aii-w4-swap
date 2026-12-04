"""ComfyUI-Aii-W4: Real Hadamard-SVDQuant W4->FP8 & SQLite Zero-Repack LoRA Swapper."""

from .nodes import (
    AiiSQLiteLoRASwapper,
    AiiTritonScaledMM,
    AiiW4FP8ModelCompressor,
    AiiWan22W4Loader,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

__all__ = [
    "AiiW4FP8ModelCompressor",
    "AiiWan22W4Loader",
    "AiiTritonScaledMM",
    "AiiSQLiteLoRASwapper",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
