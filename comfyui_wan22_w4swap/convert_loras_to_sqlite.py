"""CLI tool to index a folder of .safetensors LoRA files into an Aii SQLite LoRA bank."""

import argparse
import glob
import os
import sys

try:
    from aii_w4_swap.lora_bank import SparseSQLiteLoRASwap  # type: ignore
except ImportError:
    _sibling = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "aii-w4-swap"))
    if os.path.isdir(_sibling) and _sibling not in sys.path:
        sys.path.insert(0, _sibling)
    from aii_w4_swap.lora_bank import SparseSQLiteLoRASwap  # type: ignore


def main() -> None:
    parser = argparse.ArgumentParser(description="Index .safetensors LoRA files into Aii SQLite bank.")
    parser.add_argument("--lora-dir", required=True, help="Directory containing *.safetensors LoRA files")
    parser.add_argument("--db", default="aii_lora_bank.db", help="Output SQLite database path")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.lora_dir, "*.safetensors")))
    if not files:
        raise SystemExit(f"No .safetensors files found in {args.lora_dir}")

    bank = SparseSQLiteLoRASwap(args.db)
    try:
        for idx, path in enumerate(files, start=1):
            name = os.path.splitext(os.path.basename(path))[0]
            n_layers = bank.index_safetensors_file(adapter_id=idx, adapter_name=name, safetensors_path=path)
            print(f"[{idx}/{len(files)}] Indexed '{name}' ({n_layers} layers) -> {args.db}")
    finally:
        bank.close()


if __name__ == "__main__":
    main()
