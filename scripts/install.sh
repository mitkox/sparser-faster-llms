#!/usr/bin/env bash
set -euo pipefail

USE_UV=0
INSTALL_FLASH_ATTN=0
BUILD_TWELL=0
INSTALL_FULL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --uv)
      USE_UV=1
      shift
      ;;
    --flash-attn)
      INSTALL_FLASH_ATTN=1
      shift
      ;;
    --build-twell)
      BUILD_TWELL=1
      shift
      ;;
    --full)
      INSTALL_FULL=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/install.sh [--uv] [--flash-attn] [--build-twell] [--full]

Environment overrides:
  TORCH_VERSION       PyTorch version to install (default: 2.9.1)
  TORCH_INDEX_URL     PyTorch wheel index (default: cu130)
  TORCH_CUDA_ARCH_LIST CUDA extension target arch (default: 12.1a for GB10)

Notes:
  CUDA 13.1 systems should use PyTorch's cu130 wheels. The local CUDA 13.1
  toolkit is still used to JIT-build the TwELL extension.
  On GB10/sm_121, TwELL builds with the CUDA-core D2T backend and the standard
  packed sparse projection kernels.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "${USE_UV}" -eq 1 ]]; then
  PIP=(uv pip)
else
  PIP=(python -m pip)
fi

TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1a}"
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

"${PIP[@]}" install --upgrade pip setuptools wheel ninja packaging
"${PIP[@]}" install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"

if [[ "${INSTALL_FULL}" -eq 1 ]]; then
  "${PIP[@]}" install -r requirements.txt
else
  "${PIP[@]}" install -r requirements-demo.txt
fi

if [[ "${INSTALL_FLASH_ATTN}" -eq 1 ]]; then
  "${PIP[@]}" install flash-attn --no-build-isolation
else
  cat <<'EOF'
[install] Skipping FlashAttention by default.
[install] The old pinned wheel was CUDA 12.8/x86_64 only and is not suitable
[install] for GB10. Pass --flash-attn to attempt a local source build.
EOF
fi

if [[ "${BUILD_TWELL}" -eq 1 ]]; then
  python scripts/check_gb10_cuda.py --compile-twell
else
  python scripts/check_gb10_cuda.py
fi
