"""Hadamard-SVDQuant W4 with Associative Dynamic Rowwise-FP8 / INT8 / BF16 Execution."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

_H_CACHE = {}
_FP8_SCRATCH = {}


def get_hadamard_matrix(n: int = 64, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    cur = 1
    while cur < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        cur *= 2
    return h / math.sqrt(float(n))


def cached_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, str(device), str(dtype))
    if key not in _H_CACHE:
        _H_CACHE[key] = get_hadamard_matrix(n, device).to(dtype=dtype)
    return _H_CACHE[key]


def get_fp8_scratch(k: int, n: int, device: torch.device) -> torch.Tensor:
    """Return a column-major (k, n) float8_e4m3fn view (stride (1, k)) for torch._scaled_mm."""
    key = str(device)
    need = k * n
    buf = _FP8_SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty((max(need, 13824 * 13824),), device=device, dtype=torch.float8_e4m3fn)
        _FP8_SCRATCH[key] = buf
    return buf[:need].view(n, k).t()


if HAS_TRITON:

    @triton.jit
    def _unpack_w4_to_fp8_rowwise_kernel(
        pw_ptr,
        sc_ptr,
        w_scale_col_ptr,  # (N,) float32 per-column inverse scale
        out_ptr,
        N,
        stride_pwk,
        stride_pwn,
        stride_scg,
        stride_scn,
        stride_ok,
        stride_on,
        BLOCK_N: tl.constexpr,
    ):
        g = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 32)
        mask_n = offs_n < N

        w_inv = tl.load(w_scale_col_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        sc = tl.load(sc_ptr + g * stride_scg + offs_n * stride_scn, mask=mask_n, other=0.0).to(tl.float32) * w_inv
        p = tl.load(
            pw_ptr + (g * 32 + offs_k[:, None]) * stride_pwk + offs_n[None, :] * stride_pwn,
            mask=mask_n[None, :],
            other=0,
        )
        w_lo = (((p & 0x0F).to(tl.int8) - 8).to(tl.float32) * sc[None, :]).to(tl.float8e4nv)
        w_hi = (((p >> 4).to(tl.int8) - 8).to(tl.float32) * sc[None, :]).to(tl.float8e4nv)
        tl.store(
            out_ptr + (g * 64 + offs_k[:, None]) * stride_ok + offs_n[None, :] * stride_on,
            w_lo,
            mask=mask_n[None, :],
        )
        tl.store(
            out_ptr + (g * 64 + 32 + offs_k[:, None]) * stride_ok + offs_n[None, :] * stride_on,
            w_hi,
            mask=mask_n[None, :],
        )


def _supports_fp8_scaled_mm(device: torch.device) -> bool:
    if device.type != "cuda" or not HAS_TRITON:
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def _supports_int8_mm(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 7 and hasattr(torch, "_int_mm")


class FastHadamardSVDQuantW4Linear(nn.Module):
    """4-bit packed linear layer with zero-repack dynamic LoRA slots.

    Stores residual weights packed at 4 bits in Hadamard H_g coordinates alongside a thin
    low-rank branch (u_r, v_r) and optional hot-swapped LoRA factors (lora_u, lora_v).
    Uses Hadamard associativity:
        x @ W_res^T == (x @ H_g) @ (Q_int4 * s)^T
    Dispatches automatically to:
      - Rowwise Triton W4 -> FP8 _scaled_mm on sm_89+ (Ada/Hopper/Blackwell)
      - Associative group-dequant fallback on CPU / T4 / Ampere
    """

    def __init__(
        self,
        packed_t: torch.Tensor,      # (n_groups * 32, out_features) uint8
        scales_t: torch.Tensor,      # (n_groups, out_features) compute_dtype
        w_scale_col: torch.Tensor,   # (1, out_features) float32 per-output-channel FP8 scale
        w_scale_inv: torch.Tensor,   # (out_features,) float32 reciprocal scale
        u_r: torch.Tensor,
        v_r: torch.Tensor,
        bias: Optional[torch.Tensor],
        in_features: int,
        out_features: int,
        group: int = 64,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group = group
        self.can_fp8 = out_features % 16 == 0
        self.fp8_mode = "auto"  # "auto" | "rowwise" | "tensorwise" | "dequant"
        self.last_backend = "uninitialized"
        self.register_buffer("packed_t", packed_t)
        self.register_buffer("scales_t", scales_t)
        self.register_buffer("w_scale_col", w_scale_col)
        self.register_buffer("w_scale_inv", w_scale_inv)
        w_scalar = w_scale_col.max().reshape(1).contiguous()
        self.register_buffer("w_scale_scalar", w_scalar)
        self.register_buffer("w_scale_scalar_inv", torch.full_like(w_scale_inv, float(1.0 / w_scalar.item())))
        self.u_r = nn.Parameter(u_r, requires_grad=False)
        self.register_buffer("v_r", v_r)
        self.register_buffer("u_r_t", u_r.T.contiguous())
        self.register_buffer("v_r_t", v_r.T.contiguous())
        self.lora_u: Optional[torch.Tensor] = None
        self.lora_v: Optional[torch.Tensor] = None
        self.lora_u_t: Optional[torch.Tensor] = None
        self.lora_v_t: Optional[torch.Tensor] = None
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.u_r

    @torch.no_grad()
    def set_hot_lora(self, u_delta: torch.Tensor, v_delta: torch.Tensor) -> None:
        self.lora_u = u_delta
        self.lora_v = v_delta
        self.lora_u_t = u_delta.T.contiguous()
        self.lora_v_t = v_delta.T.contiguous()

    @torch.no_grad()
    def clear_hot_lora(self) -> None:
        self.lora_u = None
        self.lora_v = None
        self.lora_u_t = None
        self.lora_v_t = None

    def _unpack_hadamard_space(self, compute_dtype: torch.dtype) -> torch.Tensor:
        n_groups = self.scales_t.shape[0]
        lo = (self.packed_t & 0x0F).to(torch.int8) - 8
        hi = (self.packed_t >> 4).to(torch.int8) - 8
        q_lo = lo.view(n_groups, 32, self.out_features)
        q_hi = hi.view(n_groups, 32, self.out_features)
        q_full = torch.cat([q_lo, q_hi], dim=1).to(compute_dtype)
        w_scaled = q_full * self.scales_t.unsqueeze(1).to(compute_dtype)
        return w_scaled.reshape(n_groups * self.group, self.out_features)  # (in_pad, out_f)

    def _run_triton_fp8_scaled_mm(
        self, x_h: torch.Tensor, comp_dtype: torch.dtype, in_pad: int, n_groups: int
    ) -> Optional[torch.Tensor]:
        dev = x_h.device
        M = x_h.shape[0]
        w_fp8 = get_fp8_scratch(in_pad, self.out_features, dev)
        pad_m = (16 - (M % 16)) % 16
        x_work = F.pad(x_h, (0, 0, 0, pad_m)) if pad_m else x_h
        out_dtype = comp_dtype if comp_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

        if self.fp8_mode in ("auto", "rowwise"):
            _unpack_w4_to_fp8_rowwise_kernel[(n_groups, triton.cdiv(self.out_features, 128))](
                self.packed_t,
                self.scales_t,
                self.w_scale_inv,
                w_fp8,
                self.out_features,
                self.packed_t.stride(0),
                self.packed_t.stride(1),
                self.scales_t.stride(0),
                self.scales_t.stride(1),
                w_fp8.stride(0),
                w_fp8.stride(1),
                BLOCK_N=128,
            )
            s_x = (x_work.abs().amax(dim=-1, keepdim=True).float() / 240.0).clamp(min=1e-8)
            x_fp8 = (x_work / s_x.to(comp_dtype)).to(torch.float8_e4m3fn)
            try:
                out = torch._scaled_mm(
                    x_fp8,
                    w_fp8,
                    scale_a=s_x,
                    scale_b=self.w_scale_col,
                    out_dtype=out_dtype,
                )
                self.last_backend = "triton_w4_fp8_rowwise"
                return out[:M] if pad_m else out
            except RuntimeError:
                if self.fp8_mode == "rowwise":
                    return None

        if self.fp8_mode in ("auto", "tensorwise"):
            _unpack_w4_to_fp8_rowwise_kernel[(n_groups, triton.cdiv(self.out_features, 128))](
                self.packed_t,
                self.scales_t,
                self.w_scale_scalar_inv,
                w_fp8,
                self.out_features,
                self.packed_t.stride(0),
                self.packed_t.stride(1),
                self.scales_t.stride(0),
                self.scales_t.stride(1),
                w_fp8.stride(0),
                w_fp8.stride(1),
                BLOCK_N=128,
            )
            s_x = (x_work.abs().amax().float() / 240.0).clamp(min=1e-8).reshape(1)
            x_fp8 = (x_work / s_x.to(comp_dtype)).to(torch.float8_e4m3fn)
            try:
                out = torch._scaled_mm(
                    x_fp8,
                    w_fp8,
                    scale_a=s_x,
                    scale_b=self.w_scale_scalar,
                    out_dtype=out_dtype,
                )
                self.last_backend = "triton_w4_fp8_tensorwise"
                return out[:M] if pad_m else out
            except RuntimeError:
                return None

        return None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        comp_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        n_groups = self.scales_t.shape[0]
        in_pad = n_groups * self.group
        H = cached_hadamard(self.group, dev, comp_dtype)

        x_in = x.to(comp_dtype)
        x_pad = F.pad(x_in, (0, in_pad - self.in_features)) if self.in_features != in_pad else x_in
        x_h = (x_pad.view(*x_pad.shape[:-1], n_groups, self.group) @ H).reshape(-1, in_pad)

        out = None
        if self.can_fp8 and self.fp8_mode != "dequant" and _supports_fp8_scaled_mm(dev):
            out = self._run_triton_fp8_scaled_mm(x_h, comp_dtype, in_pad, n_groups)

        if out is None:
            w_mat = self._unpack_hadamard_space(comp_dtype)
            out = x_h @ w_mat
            self.last_backend = "associative_dequant"

        x2d = x_in.reshape(-1, self.in_features)
        v_rt = self.v_r_t if self.v_r_t.dtype == comp_dtype else self.v_r_t.to(comp_dtype)
        u_rt = self.u_r_t if self.u_r_t.dtype == comp_dtype else self.u_r_t.to(comp_dtype)
        lr = (x2d @ v_rt) @ u_rt
        if self.lora_u_t is not None and self.lora_v_t is not None:
            lv_t = self.lora_v_t if self.lora_v_t.dtype == comp_dtype else self.lora_v_t.to(comp_dtype)
            lu_t = self.lora_u_t if self.lora_u_t.dtype == comp_dtype else self.lora_u_t.to(comp_dtype)
            lr = lr + (x2d @ lv_t) @ lu_t

        out = (out if out.dtype == comp_dtype else out.to(comp_dtype)) + lr
        if self.bias is not None:
            out = out + (self.bias if self.bias.dtype == comp_dtype else self.bias.to(comp_dtype))
        res = out.view(*x.shape[:-1], self.out_features)
        return res if res.dtype == x.dtype else res.to(dtype=x.dtype)


@torch.no_grad()
def pack_hadamard_svdquant(
    lin: nn.Linear,
    rank: int = 32,
    group: int = 64,
    dev: Optional[torch.device] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[nn.Module, float, int, int, bool]:
    target_dev = dev if dev is not None else lin.weight.device
    w = lin.weight.detach().to(target_dev, dtype=torch.float32)
    out_f, in_f = w.shape
    raw_b = w.numel() * 2

    if min(w.shape) < rank * 2:
        copy_lin = nn.Linear(in_f, out_f, bias=(lin.bias is not None), device=target_dev, dtype=compute_dtype)
        copy_lin.weight.data.copy_(w.to(compute_dtype))
        if lin.bias is not None:
            copy_lin.bias.data.copy_(lin.bias.detach().to(target_dev, dtype=compute_dtype))
        return copy_lin, 99.0, raw_b, raw_b, False

    u, s, v = torch.svd_lowrank(w, q=min(min(w.shape), rank + 6), niter=2)
    r = min(rank, s.shape[0])
    u_r = (u[:, :r] * s[:r]).to(compute_dtype).contiguous()
    v_r = v[:, :r].T.to(compute_dtype).contiguous()
    res = w - (u_r.float() @ v_r.float())

    pad_in = (group - (in_f % group)) % group
    res_p = F.pad(res, (0, pad_in)) if pad_in else res
    in_pad = res_p.shape[1]
    n_groups = in_pad // group

    H = get_hadamard_matrix(group, target_dev)
    g = res_p.view(out_f, n_groups, group)
    g_t = g @ H
    sc = g_t.abs().amax(dim=-1, keepdim=True) / 7.0 + 1e-8
    q = torch.round(g_t / sc).clamp(-8, 7).to(torch.int8)

    q_tr = q.permute(1, 2, 0).contiguous() + 8  # (n_groups, 64, out_f)
    packed_t = ((q_tr[:, 32:, :].to(torch.uint8) << 4) | q_tr[:, :32, :].to(torch.uint8)).reshape(n_groups * 32, out_f).contiguous()
    scales_t = sc.squeeze(-1).to(compute_dtype).T.contiguous()

    # Exact per-output-channel FP8 normalization scales
    col_max = (scales_t.float().amax(dim=0) * 7.0).clamp(min=1e-8)
    w_scale_col = (col_max / 240.0).reshape(1, out_f).contiguous()
    w_scale_inv = (1.0 / (col_max / 240.0)).contiguous()

    lo = (packed_t & 0x0F).to(torch.int8) - 8
    hi = (packed_t >> 4).to(torch.int8) - 8
    uq = torch.cat([lo.view(n_groups, 32, out_f), hi.view(n_groups, 32, out_f)], dim=1).permute(2, 0, 1).float()
    w_rec = ((uq * scales_t.T.float().unsqueeze(-1)) @ H).view(out_f, in_pad)[:, :in_f] + (u_r.float() @ v_r.float())
    snr = 20.0 * math.log10((w.norm().item() + 1e-12) / ((w - w_rec).norm().item() + 1e-12))

    packed_b = packed_t.numel() + scales_t.numel() * 2 + u_r.numel() * 2 + v_r.numel() * 2
    bias_out = lin.bias.detach().to(target_dev, dtype=compute_dtype) if lin.bias is not None else None
    mod = FastHadamardSVDQuantW4Linear(
        packed_t, scales_t, w_scale_col, w_scale_inv, u_r, v_r, bias_out, in_f, out_f, group=group
    )
    return mod, snr, packed_b, raw_b, True


def replace_linear_with_w4(
    module: nn.Module,
    rank: int = 32,
    group: int = 64,
    dev: Optional[torch.device] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    prefix: str = "",
    registry: Optional[dict] = None,
) -> dict:
    if registry is None:
        registry = {"raw_bytes": 0, "packed_bytes": 0, "snrs": [], "modules": {}}
    for child_name, child in list(module.named_children()):
        full = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.Linear) and "lora_" not in full:
            q_mod, snr, qb, rb, qf = pack_hadamard_svdquant(
                child, rank=rank, group=group, dev=dev, compute_dtype=compute_dtype
            )
            setattr(module, child_name, q_mod)
            registry["raw_bytes"] += rb
            registry["packed_bytes"] += qb
            if qf:
                registry["snrs"].append(snr)
                registry["modules"][full] = q_mod
        else:
            replace_linear_with_w4(child, rank, group, dev, compute_dtype, full, registry)
    return registry
