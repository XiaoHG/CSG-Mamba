#!/usr/bin/env bash
# Create a CUDA-enabled Linux/WSL environment for CSG-Mamba.
# The script creates the environment but deliberately does not activate it in
# the calling shell.  After it finishes, run: conda activate polyp_seg_mamba

set -euo pipefail

ENV_NAME="${CSGMAMBA_ENV_NAME:-polyp_seg_mamba}"
PYTHON_VERSION="3.10"
TORCH_VERSION="2.4.1"
TORCHVISION_VERSION="0.19.1"
TORCHAUDIO_VERSION="2.4.1"

if ! command -v conda >/dev/null 2>&1; then
    echo "错误：未找到 conda。请先在 WSL 中安装 Miniconda/Anaconda。" >&2
    exit 1
fi

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "错误：该脚本应在 WSL/Linux 终端中运行。" >&2
    exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "警告：未找到 nvidia-smi。请确认 WSL2 已启用 NVIDIA GPU 支持。" >&2
fi

echo "[1/5] 安装编译工具（需要 sudo；若系统已有则会自动跳过）..."
if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y build-essential ninja-build
fi

if conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    echo "[2/5] Conda 环境 $ENV_NAME 已存在，复用该环境。"
else
    echo "[2/5] 创建 Conda 环境 $ENV_NAME ..."
    conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
fi

run_in_env() {
    conda run --no-capture-output -n "$ENV_NAME" "$@"
}

echo "[3/5] 安装 PyTorch ${TORCH_VERSION}（CUDA 12.4 runtime）..."
run_in_env python -m pip install --upgrade pip setuptools wheel
run_in_env python -m pip install \
    "torch==${TORCH_VERSION}+cu124" \
    "torchvision==${TORCHVISION_VERSION}+cu124" \
    "torchaudio==${TORCHAUDIO_VERSION}+cu124" \
    --index-url https://download.pytorch.org/whl/cu124

echo "[4/5] 安装项目依赖和 Mamba CUDA 扩展..."
# Install the project's non-Mamba dependencies without allowing an unpinned
# requirements.txt entry to replace the verified PyTorch version above.
run_in_env bash -c "grep -Ev '^(torch|torchvision|causal-conv1d|mamba-ssm)($|[<=>])' requirements.txt | python -m pip install -r /dev/stdin"
run_in_env python -m pip install "causal-conv1d==1.4.0" "mamba-ssm==2.2.2" --no-build-isolation

echo "[5/5] 验证 PyTorch、CUDA 和 selective_scan..."
run_in_env python - <<'PY'
import torch
print("torch:", torch.__version__)
print("torch CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA 不可用：请先检查 WSL2 NVIDIA 驱动和 GPU 配置。")
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
print("selective_scan_fn:", selective_scan_fn)
PY

echo
echo "安装完成。请手动执行："
echo "  conda activate $ENV_NAME"
echo "  python train.py --network csgmamba --datasets kvasir --guide_type csg --epochs 1"
