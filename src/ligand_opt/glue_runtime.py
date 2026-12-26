"""Optional PyTorch allocator cap for the two local Python predictor subprocesses."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def limited_command(cmd, env):
    """Keep predictor arguments, interpreter, seeds and cache identity unchanged."""
    budget = env.get("LIGOPT_TORCH_MEMORY_MIB")
    if not budget:
        return cmd
    if not budget.isdecimal() or not 256 <= int(budget) <= 1_048_576:
        raise ValueError("Invalid PyTorch GPU memory cap")
    program = Path(cmd[0]).resolve()
    if program.name not in {"boltz", "run_openfold"}:
        raise ValueError("Unexpected predictor")
    python = program.with_name("python")
    if not python.is_file():
        raise ValueError("Expected the predictor's Python environment")
    return [str(python), str(Path(__file__).resolve()), *cmd]


if __name__ == "__main__":
    import runpy

    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single visible GPU for a capped prediction")
    budget = int(os.environ["LIGOPT_TORCH_MEMORY_MIB"]) * 1024**2
    free, total = torch.cuda.mem_get_info(0)
    if free < budget + 2 * 1024**3:
        raise RuntimeError("Insufficient free memory for a capped prediction")
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), device=0)
    print("PyTorch allocator cap in MiB", budget // 1024**2, flush=True)
    sys.argv = sys.argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        print(
            "PyTorch peak allocated and reserved MiB",
            torch.cuda.max_memory_allocated(0) // 1024**2,
            torch.cuda.max_memory_reserved(0) // 1024**2,
            "allocation failures",
            torch.cuda.memory_stats(0).get("num_ooms", 0),
            flush=True,
        )
