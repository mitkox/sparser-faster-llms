#!/usr/bin/env python3
"""Preflight checks for GB10/CUDA TwELL usage."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils import cpp_extension

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def configure_cuda_home() -> str | None:
    candidates: list[Path] = []
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))
    torch_cuda = getattr(torch.version, "cuda", None)
    if torch_cuda:
        candidates.append(Path(f"/usr/local/cuda-{torch_cuda}"))
    candidates.extend([Path("/usr/local/cuda-13.1"), Path("/usr/local/cuda")])

    cuda_home = next((candidate for candidate in candidates if candidate.exists()), None)
    if cuda_home is None:
        return None

    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDA_PATH"] = str(cuda_home)
    cpp_extension.CUDA_HOME = str(cuda_home)
    return str(cuda_home)


def default_arch_list() -> str:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if major >= 12:
            return f"{major}.{minor}a"
        if major == 9:
            return "9.0a"
    return os.environ.get("TORCH_CUDA_ARCH_LIST", "12.1a")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-twell", action="store_true")
    parser.add_argument(
        "--force-twell",
        action="store_true",
        help="Deprecated; TwELL now selects the GB10-compatible D2T backend automatically.",
    )
    args = parser.parse_args()

    cuda_home = configure_cuda_home()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", default_arch_list())

    print(f"torch={torch.__version__}")
    print(f"torch_cuda={getattr(torch.version, 'cuda', None)}")
    print(f"cuda_available={torch.cuda.is_available()}")
    print(f"CUDA_HOME={cuda_home or '<not found>'}")
    print(f"TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST')}")

    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(device_index)
        print(f"device={torch.cuda.get_device_name(device_index)}")
        print(f"compute_capability={capability[0]}.{capability[1]}")

    if args.compile_twell:
        if cuda_home is None:
            raise RuntimeError("CUDA_HOME was not found; install/export the CUDA toolkit first.")
        from custom_models.twell_modules import twell

        print("compiling_twell=twell_d2t")
        twell.get_ext(algorithms=["twell_d2t"], verbose=True)
        print("compiling_twell=ok")


if __name__ == "__main__":
    main()
