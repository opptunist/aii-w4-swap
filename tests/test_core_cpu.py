"""Fast CPU sanity tests for aii-w4-swap (lightweight tiny tensors only)."""

import os
import tempfile
import numpy as np
import torch
import torch.nn as nn

from aii_w4_swap import (
    FastHadamardSVDQuantW4Linear,
    SparseSQLiteLoRASwap,
    merge_sparse_svd_ziplora,
    replace_linear_with_w4,
)


def main() -> None:
    torch.manual_seed(0)
    # 1. Realistic structured weight (rank-16 signal + whitened noise, matching real DiT spectra)
    lin_struct = nn.Linear(128, 128)
    with torch.no_grad():
        u_s = torch.randn(128, 12)
        v_s = torch.randn(12, 128)
        lin_struct.weight.copy_((u_s @ v_s) * 0.1 + torch.randn(128, 128) * 0.01)
    model = nn.Sequential(lin_struct, nn.SiLU(), nn.Linear(128, 128))
    x = torch.randn(8, 128)
    with torch.no_grad():
        y_ref = model(x)

    stats = replace_linear_with_w4(model, rank=16, group=64, compute_dtype=torch.float32)
    assert len(stats["modules"]) == 2
    assert isinstance(model[0], FastHadamardSVDQuantW4Linear)
    with torch.no_grad():
        y_w4 = model(x)
    rel_err = float((y_w4 - y_ref).norm() / (y_ref.norm() + 1e-8))
    assert rel_err < 0.10, f"Unexpected structured W4 error: {rel_err}"

    # Verify exact Hadamard associativity on packed layer output vs explicit dequantized dense matrix
    mod0 = model[0]
    from aii_w4_swap.quant import cached_hadamard
    H = cached_hadamard(64, x.device, torch.float32)
    w_dense_res = (mod0._unpack_hadamard_space(torch.float32).T.view(128, 2, 64) @ H).reshape(128, 128)
    w_dense_full = w_dense_res + (mod0.u_r @ mod0.v_r)
    y_explicit = torch.nn.functional.linear(x, w_dense_full, mod0.bias)
    assoc_diff = float((mod0(x) - y_explicit).abs().max().item())
    assert assoc_diff < 1e-4, f"Hadamard associativity mismatch: {assoc_diff}"

    # Test Sparse-SVD ZipLoRA-Ortho + 100-entry SQLite hot-swap
    d1 = torch.randn(128, 128) * 0.02
    d2 = torch.randn(128, 128) * 0.50  # Simulate Frobenius norm imbalance
    u_m, v_m, telem = merge_sparse_svd_ziplora({"anchor": d1, "style": d2}, {"anchor": 0.9, "style": 0.5}, anchor="anchor", svd_k=16)
    assert telem["cos_after"] <= telem["cos_before"] + 1e-6

    db_p = os.path.join(tempfile.gettempdir(), "test_aii_lora_swap.db")
    if os.path.exists(db_p):
        os.remove(db_p)
    bank = SparseSQLiteLoRASwap(db_p, n_atoms=64, top_k=32, core_rank=16)
    rng = np.random.default_rng(7)
    bank.insert_batch([(i, f"lora_{i}", rng.integers(0, 64, 32, np.uint16), rng.integers(-60, 60, 32, np.int8)) for i in range(100)])
    swap_ms = bank.hotswap_w4_modules(stats["modules"], {"0": (u_m, v_m), "2": (u_m, v_m)}, adapter_id=42)
    with torch.no_grad():
        y_swapped = model(x)
    assert float((y_swapped - y_w4).norm()) > 1e-5
    bank.close()
    print(f"CPU_UNIT_TEST_OK | w4_rel_err={rel_err:.4f} | assoc_diff={assoc_diff:.2e} | mean_snr={np.mean(stats['snrs']):.2f}dB | swap_ms={swap_ms:.2f}")


def test_comfy_nodes_e2e() -> None:
    """Verify real ComfyUI node wrappers (ModelPatcher mock + SQLite persistence + comfyui-wan22-w4swap)."""
    import importlib.util
    import sys

    class _InnerModel:
        def __init__(self, net: nn.Module) -> None:
            self.diffusion_model = net

    class _FakeModelPatcher:
        def __init__(self, net: nn.Module) -> None:
            self.model = _InnerModel(net)

        def clone(self) -> "_FakeModelPatcher":
            return _FakeModelPatcher(self.model.diffusion_model)

    nodes_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "comfyui_wan22_w4swap", "nodes.py")
    )
    if not os.path.exists(nodes_path):
        nodes_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "comfyui-wan22-w4swap", "nodes.py")
        )
    spec = importlib.util.spec_from_file_location("comfyui_wan22_w4swap_nodes", nodes_path)
    nodes_mod = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_wan22_w4swap_nodes"] = nodes_mod
    spec.loader.exec_module(nodes_mod)

    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
    x = torch.randn(4, 128)
    with torch.no_grad():
        y_base = net(x)

    patcher = _FakeModelPatcher(net)
    (q_patcher,) = nodes_mod.AiiWan22W4Loader().load_w4_model(svd_rank=16, group_size=64, precision="auto", model=patcher)
    (q_patcher,) = nodes_mod.AiiTritonScaledMM().apply_triton_kernel(model=q_patcher, fp8_mode="auto", preallocate_scratch=False)

    with torch.no_grad():
        y_quant = q_patcher.model.diffusion_model(x)

    # Populate a real SQLite factor bank on disk and swap via AiiSQLiteLoRASwapper
    db_path = os.path.join(tempfile.gettempdir(), "test_comfy_lora_bank.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    bank = SparseSQLiteLoRASwap(db_path, n_atoms=64, top_k=32, core_rank=16)
    bank.save_factor_bank(
        1,
        "cinematic_action_v2",
        {
            "0": (torch.randn(128, 16) * 0.05, torch.randn(16, 128) * 0.05),
            "2": (torch.randn(128, 16) * 0.05, torch.randn(16, 128) * 0.05),
        },
    )
    bank.save_factor_bank(
        2,
        "film_grain",
        {
            "0": (torch.randn(128, 16) * 0.08, torch.randn(16, 128) * 0.08),
            "2": (torch.randn(128, 16) * 0.08, torch.randn(16, 128) * 0.08),
        },
    )
    bank.close()

    swapper = nodes_mod.AiiSQLiteLoRASwapper()
    (q_patcher, telem1) = swapper.swap_lora(q_patcher, db_path, "cinematic_action_v2", 1.0, "film_grain", 0.5)
    assert "2/2 W4 layers swapped" in telem1
    with torch.no_grad():
        y_lora = q_patcher.model.diffusion_model(x)
    assert float((y_lora - y_quant).norm()) > 1e-4

    # Clearing via "none" must restore exact quantized output
    (q_patcher, telem_clr) = swapper.swap_lora(q_patcher, db_path, "none", 1.0)
    assert "0/2 W4 layers swapped" in telem_clr
    with torch.no_grad():
        y_cleared = q_patcher.model.diffusion_model(x)
    assert float((y_cleared - y_quant).abs().max()) < 1e-6

    q_err = float((y_quant - y_base).norm() / (y_base.norm() + 1e-8))
    print(f"COMFY_NODES_E2E_OK | quant_rel_err={q_err:.4f} | lora_delta={float((y_lora - y_quant).norm()):.4f}")

    # Test real Kohya/Diffusers LoRA state dict parsing + prefix/underscore matching
    class _ToyDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([nn.ModuleDict({"attn": nn.ModuleDict({"to_q": nn.Linear(128, 128)})})])

        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            return self.blocks[0]["attn"]["to_q"](x_in)

    dit = _ToyDiT()
    (q_dit,) = nodes_mod.AiiWan22W4Loader().load_w4_model(svd_rank=16, group_size=64, precision="auto", model=dit)
    with torch.no_grad():
        y_dit_base = q_dit(x)

    sd_lora = {
        "diffusion_model.blocks.0.attn.to_q.lora_up.weight": torch.randn(128, 8) * 0.1,
        "diffusion_model.blocks.0.attn.to_q.lora_down.weight": torch.randn(8, 128) * 0.1,
        "diffusion_model.blocks.0.attn.to_q.alpha": torch.tensor(16.0),
    }
    db_sd = os.path.join(tempfile.gettempdir(), "test_lora_sd.db")
    if os.path.exists(db_sd):
        os.remove(db_sd)
    b2 = SparseSQLiteLoRASwap(db_sd)
    n_idx = b2.index_state_dict_lora(10, "kohya_test", sd_lora)
    b2.close()
    assert n_idx == 1
    (q_dit, telem_sd) = swapper.swap_lora(q_dit, db_sd, "kohya_test", 1.0)
    assert "1/1 W4 layers swapped" in telem_sd
    with torch.no_grad():
        y_dit_lora = q_dit(x)
    assert float((y_dit_lora - y_dit_base).norm()) > 1e-4
    print(f"LORA_SD_PARSE_OK | indexed={n_idx} | delta={float((y_dit_lora - y_dit_base).norm()):.4f}")


if __name__ == "__main__":
    main()
    test_comfy_nodes_e2e()
