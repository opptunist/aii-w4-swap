"""ComfyUI node entrypoint backed by the real aii_w4_swap package (no mock stubs)."""

import os
import sys

try:
    from aii_w4_swap.comfy_bridge import (  # type: ignore
        AiiSQLiteLoRASwapper,
        AiiTritonScaledMM,
        AiiW4FP8ModelCompressor,
        AiiWan22W4Loader,
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
    )
except ImportError:
    for _cand in (
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aii-w4-swap")),
    ):
        if os.path.isdir(os.path.join(_cand, "aii_w4_swap")) and _cand not in sys.path:
            sys.path.insert(0, _cand)
    from aii_w4_swap.comfy_bridge import (  # type: ignore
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
