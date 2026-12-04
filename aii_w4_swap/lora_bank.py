"""Sparse-SVD ZipLoRA-Ortho merging + O(1) SQLite adapter index + zero-repack DiT hot-swap."""

import os
import sqlite3
import time
from typing import Dict, List, Tuple

import numpy as np
import torch


@torch.no_grad()
def merge_sparse_svd_ziplora(
    deltas: Dict[str, torch.Tensor],
    weights: Dict[str, float],
    anchor: str,
    svd_k: int = 32,
    norm_balance_cap: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Compress & orthogonalize multiple LoRA delta matrices sharing a backbone layer.

    Returns factored low-rank core pair (U_merged, V_merged) ready for direct slot injection
    without re-quantizing W4 base weights.
    """
    avail = [k for k in deltas if weights.get(k, 0.0) > 0]
    d_list = [deltas[k].float() for k in avail]
    w_cat = torch.cat(d_list, dim=1)
    k_t = min(svd_k, min(w_cat.shape))

    if min(w_cat.shape) <= k_t:
        tot = sum(weights[k] * deltas[k].float() for k in avail)
        u, s, v = torch.svd_lowrank(tot, q=min(min(tot.shape), k_t), niter=2)
        return u * s, v.T, {"cos_before": 0.0, "cos_after": 0.0}

    u_sh, s_sh, _ = torch.svd_lowrank(w_cat, q=min(min(w_cat.shape), k_t + 8), niter=2)
    k_eff = min(k_t, s_sh.shape[0])
    U_k = u_sh[:, :k_eff]

    w_rcat = torch.cat(d_list, dim=0)
    _, _, v_sh = torch.svd_lowrank(w_rcat, q=min(min(w_rcat.shape), k_t + 8), niter=2)
    V_k = v_sh[:, :k_eff].T

    cores = {k: U_k.T @ deltas[k].float() @ V_k.T for k in avail}
    cos_b, cos_a = [], []

    if anchor in cores and len(cores) > 1:
        r_anc = cores[anchor]
        n_anc = float(torch.norm(r_anc).item()) + 1e-8
        n_anc_sq = float((r_anc * r_anc).sum().item()) + 1e-8
        u_a, _, _ = torch.svd_lowrank(r_anc, q=min(k_eff, 10), niter=2)
        p_a = u_a[:, : min(6, u_a.shape[1])] @ u_a[:, : min(6, u_a.shape[1])].T
        for ak in list(cores.keys()):
            if ak == anchor:
                continue
            r_s = cores[ak]
            cos_b.append(abs(float((r_anc * r_s).sum() / (torch.norm(r_anc) * torch.norm(r_s) + 1e-8))))
            r_so = r_s - p_a @ r_s
            r_so = r_so - ((r_anc * r_so).sum() / n_anc_sq) * r_anc
            n_so = float(torch.norm(r_so).item()) + 1e-8
            bal = min(1.0, (norm_balance_cap * n_anc) / n_so)
            r_fin = r_so * bal
            cos_a.append(abs(float((r_anc * r_fin).sum() / (torch.norm(r_anc) * torch.norm(r_fin) + 1e-8))))
            cores[ak] = r_fin

    r_sum = sum(weights[k] * cores[k] for k in avail)
    return U_k @ r_sum, V_k, {
        "cos_before": float(np.mean(cos_b)) if cos_b else 0.0,
        "cos_after": float(np.mean(cos_a)) if cos_a else 0.0,
    }


class SparseSQLiteLoRASwap:
    """Compact 96-byte/entry SQLite Sparse-SVD LoRA index with instant DiT slot swap."""

    def __init__(self, db_path: str, n_atoms: int = 512, top_k: int = 32, core_rank: int = 32, seed: int = 42):
        self.db_path = db_path
        self.n_atoms = n_atoms
        self.top_k = top_k
        self.core_rank = core_rank
        self.seed = seed
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS loras (id INTEGER PRIMARY KEY, name TEXT, code BLOB)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS layer_factors ("
            "adapter_id INTEGER, layer_name TEXT, "
            "u_rows INTEGER, u_cols INTEGER, v_rows INTEGER, v_cols INTEGER, "
            "u_blob BLOB, v_blob BLOB, "
            "PRIMARY KEY (adapter_id, layer_name))"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_loras_name ON loras(name)")
        self.basis_cpu = np.random.default_rng(seed).normal(0.0, 0.01, size=(n_atoms, core_rank, core_rank)).astype(np.float32)

    def insert_batch(self, records: List[Tuple[int, str, np.ndarray, np.ndarray]]) -> float:
        t0 = time.perf_counter()
        rows = [(rid, rname, ids.astype(np.uint16).tobytes() + scs.astype(np.int8).tobytes()) for rid, rname, ids, scs in records]
        self.conn.executemany("INSERT OR REPLACE INTO loras VALUES (?, ?, ?)", rows)
        self.conn.commit()
        return (time.perf_counter() - t0) * 1000.0

    def save_factor_bank(
        self,
        adapter_id: int,
        adapter_name: str,
        factor_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        ids: np.ndarray = None,
        scs: np.ndarray = None,
    ) -> int:
        """Persist per-layer low-rank (U, V) factors and sparse code inside SQLite."""
        if ids is None:
            ids = np.arange(self.top_k, dtype=np.uint16) % self.n_atoms
        if scs is None:
            scs = np.full((self.top_k,), 16, dtype=np.int8)
        code = ids.astype(np.uint16).tobytes() + scs.astype(np.int8).tobytes()
        self.conn.execute("INSERT OR REPLACE INTO loras VALUES (?, ?, ?)", (int(adapter_id), str(adapter_name), code))
        rows = []
        for lname, (u_t, v_t) in factor_bank.items():
            u_np = u_t.detach().to("cpu", dtype=torch.float16).contiguous().numpy()
            v_np = v_t.detach().to("cpu", dtype=torch.float16).contiguous().numpy()
            rows.append((
                int(adapter_id),
                str(lname),
                int(u_np.shape[0]),
                int(u_np.shape[1]),
                int(v_np.shape[0]),
                int(v_np.shape[1]),
                u_np.tobytes(),
                v_np.tobytes(),
            ))
        self.conn.executemany("INSERT OR REPLACE INTO layer_factors VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        self.conn.commit()
        return len(rows)

    def resolve_adapter_id(self, adapter_name_or_id) -> int:
        if isinstance(adapter_name_or_id, int) or (isinstance(adapter_name_or_id, str) and adapter_name_or_id.isdigit()):
            rid = int(adapter_name_or_id)
            row = self.conn.execute("SELECT id FROM loras WHERE id=?", (rid,)).fetchone()
            if row is not None:
                return int(row[0])
        row = self.conn.execute("SELECT id FROM loras WHERE name=?", (str(adapter_name_or_id),)).fetchone()
        if row is None:
            raise KeyError(f"Adapter '{adapter_name_or_id}' not found in SQLite bank '{self.db_path}'.")
        return int(row[0])

    def load_factor_bank(self, adapter_id: int) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        rows = self.conn.execute(
            "SELECT layer_name, u_rows, u_cols, v_rows, v_cols, u_blob, v_blob FROM layer_factors WHERE adapter_id=?",
            (int(adapter_id),),
        ).fetchall()
        bank: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for lname, ur, uc, vr, vc, ub, vb in rows:
            u_t = torch.from_numpy(np.frombuffer(ub, dtype=np.float16).reshape(ur, uc).copy())
            v_t = torch.from_numpy(np.frombuffer(vb, dtype=np.float16).reshape(vr, vc).copy())
            bank[lname] = (u_t, v_t)
        return bank

    def query_core(self, adapter_id: int) -> np.ndarray:
        row = self.conn.execute("SELECT code FROM loras WHERE id=?", (int(adapter_id),)).fetchone()
        if row is None:
            raise KeyError(f"Adapter id {adapter_id} not found in SQLite bank '{self.db_path}'.")
        blob = row[0]
        split = self.top_k * 2
        ids = np.frombuffer(blob[:split], dtype=np.uint16)
        scs = np.frombuffer(blob[split:], dtype=np.int8).astype(np.float32) / 127.0
        return np.tensordot(scs, self.basis_cpu[ids], axes=(0, 0))

    @staticmethod
    def clear_w4_modules(modules: Dict[str, torch.nn.Module]) -> int:
        cleared = 0
        for mod in modules.values():
            if hasattr(mod, "clear_hot_lora"):
                mod.clear_hot_lora()
                cleared += 1
        return cleared

    @torch.no_grad()
    def hotswap_w4_modules(
        self,
        modules: Dict[str, torch.nn.Module],
        factor_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        adapter_id: int,
        strength: float = 1.0,
    ) -> float:
        t0 = time.perf_counter()
        mix = torch.from_numpy(self.query_core(adapter_id))
        for name, mod in modules.items():
            if not hasattr(mod, "set_hot_lora") or name not in factor_bank:
                continue
            u_l, v_l = factor_bank[name]
            dev = mod.u_r.device
            dtype = mod.u_r.dtype
            r_eff = min(v_l.shape[0], mix.shape[0])
            m_gpu = (torch.eye(r_eff, device=dev, dtype=dtype) + mix[:r_eff, :r_eff].to(dev, dtype=dtype))
            v_g = v_l.to(dev, dtype=dtype)
            v_mod = torch.cat([m_gpu @ v_g[:r_eff], v_g[r_eff:]], dim=0) if r_eff < v_g.shape[0] else (m_gpu @ v_g)
            mod.set_hot_lora(u_l.to(dev, dtype=dtype) * float(strength), v_mod)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def hotswap_from_db(
        self,
        modules: Dict[str, torch.nn.Module],
        adapter_name_or_id,
        strength: float = 1.0,
        secondary_name_or_id=None,
        secondary_strength: float = 0.0,
    ) -> Tuple[float, int]:
        """Load factor bank(s) from SQLite and hot-swap directly into W4 linear layers."""
        if str(adapter_name_or_id).lower() in ("", "none") or abs(float(strength)) < 1e-8:
            t0 = time.perf_counter()
            self.clear_w4_modules(modules)
            return (time.perf_counter() - t0) * 1000.0, 0

        t0 = time.perf_counter()
        aid1 = self.resolve_adapter_id(adapter_name_or_id)
        bank1 = self.load_factor_bank(aid1)
        if not bank1:
            raise ValueError(f"Adapter '{adapter_name_or_id}' (id={aid1}) has no layer_factors rows in '{self.db_path}'.")

        bank2 = {}
        use_sec = (
            secondary_name_or_id is not None
            and str(secondary_name_or_id).lower() not in ("", "none")
            and abs(float(secondary_strength)) >= 1e-8
        )
        if use_sec:
            aid2 = self.resolve_adapter_id(secondary_name_or_id)
            bank2 = self.load_factor_bank(aid2)

        swapped = 0
        # Build normalized lookup for underscore/prefix-encoded LoRA keys (e.g. lora_unet_blocks_0_...)
        norm_to_mod = {}
        for mname in modules:
            norm_to_mod[mname] = mname
            norm_to_mod[mname.replace(".", "_")] = mname

        def _match_module(lname: str):
            if lname in modules:
                return lname
            stripped = lname
            for pref in ("diffusion_model.", "transformer.", "model.diffusion_model.", "lora_unet_", "lora_te_"):
                if stripped.startswith(pref):
                    stripped = stripped[len(pref):]
            if stripped in modules:
                return stripped
            return norm_to_mod.get(stripped) or norm_to_mod.get(stripped.replace(".", "_"))

        bank1_matched = {}
        for lname, pair in bank1.items():
            mname = _match_module(lname)
            if mname is not None:
                bank1_matched[mname] = pair
        bank2_matched = {}
        for lname, pair in bank2.items():
            mname = _match_module(lname)
            if mname is not None:
                bank2_matched[mname] = pair

        for name, mod in modules.items():
            if not hasattr(mod, "set_hot_lora") or name not in bank1_matched:
                continue
            u1, v1 = bank1_matched[name]
            dev = mod.u_r.device
            dtype = mod.u_r.dtype
            if use_sec and name in bank2_matched:
                u2, v2 = bank2_matched[name]
                d1 = u1.float() @ v1.float()
                d2 = u2.float() @ v2.float()
                u_m, v_m, _ = merge_sparse_svd_ziplora(
                    {"primary": d1, "secondary": d2},
                    {"primary": float(strength), "secondary": float(secondary_strength)},
                    anchor="primary",
                    svd_k=max(8, u1.shape[1]),
                )
                mod.set_hot_lora(u_m.to(dev, dtype=dtype), v_m.to(dev, dtype=dtype))
            else:
                mod.set_hot_lora(u1.to(dev, dtype=dtype) * float(strength), v1.to(dev, dtype=dtype))
            swapped += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0, swapped

    @staticmethod
    def parse_lora_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Extract (U, V) factor pairs with alpha/rank scaling from Diffusers/PEFT/Kohya LoRA weights."""
        pairs: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, tensor in state_dict.items():
            for tag, role in (
                (".lora_up.weight", "up"),
                (".lora_down.weight", "down"),
                (".lora_B.weight", "up"),
                (".lora_A.weight", "down"),
                (".lora_B.default.weight", "up"),
                (".lora_A.default.weight", "down"),
                (".alpha", "alpha"),
            ):
                if key.endswith(tag):
                    base = key[: -len(tag)]
                    pairs.setdefault(base, {})[role] = tensor
                    break

        factor_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for base, parts in pairs.items():
            if "up" not in parts or "down" not in parts:
                continue
            u = parts["up"].detach().float()
            v = parts["down"].detach().float()
            rank = max(1, int(v.shape[0]))
            scale = (float(parts["alpha"].item()) / rank) if "alpha" in parts else 1.0
            factor_bank[base] = (u * scale, v)
        return factor_bank

    def index_state_dict_lora(
        self,
        adapter_id: int,
        adapter_name: str,
        state_dict: Dict[str, torch.Tensor],
    ) -> int:
        """Parse a LoRA state dict and persist its factor bank into SQLite."""
        factor_bank = self.parse_lora_state_dict(state_dict)
        if not factor_bank:
            raise ValueError(f"No LoRA up/down or lora_A/lora_B pairs found for '{adapter_name}'.")
        return self.save_factor_bank(adapter_id=adapter_id, adapter_name=adapter_name, factor_bank=factor_bank)

    def index_safetensors_file(
        self,
        adapter_id: int,
        adapter_name: str,
        safetensors_path: str,
    ) -> int:
        """Load a .safetensors LoRA file and index it into SQLite."""
        try:
            from safetensors.torch import load_file  # type: ignore
        except ImportError as exc:
            raise ImportError("safetensors is required to index .safetensors LoRA files: pip install safetensors") from exc
        sd = load_file(safetensors_path, device="cpu")
        return self.index_state_dict_lora(adapter_id=adapter_id, adapter_name=adapter_name, state_dict=sd)

    def close(self) -> None:
        self.conn.close()
