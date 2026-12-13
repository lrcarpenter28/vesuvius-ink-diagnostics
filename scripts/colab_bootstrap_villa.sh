#!/usr/bin/env bash
# Idempotent Ubuntu Linux bootstrap script for Google Colab Pro+ runtimes.
# Installs the exact 23 native C++ build packages required by ScrollPrize/villa
# (.github/workflows/test-vesuvius.yml), installs uv, clones/checks out a pinned
# ScrollPrize/villa commit, runs `uv sync --extra models --extra tests` (Python 3.14),
# and verifies CUDA + vesuvius + vc_reader.

set -euo pipefail

VILLA_DIR="${VILLA_DIR:-/content/villa}"
VILLA_REPO="${VILLA_REPO:-https://github.com/ScrollPrize/villa.git}"
VILLA_COMMIT="${VILLA_COMMIT:-f182f60bde294c50583515b7a1e97e44386af848}"
WHEEL_CACHE_REPO="${VESUVIUS_WHEEL_CACHE_REPO:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --commit)
      VILLA_COMMIT="$2"
      shift 2
      ;;
    --dir)
      VILLA_DIR="$2"
      shift 2
      ;;
    --wheel-cache-repo)
      WHEEL_CACHE_REPO="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

echo "[bootstrap] Installing 23 native Ubuntu C++ dependencies for ScrollPrize/villa..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends -qq \
  build-essential \
  curl \
  git \
  libblosc-dev \
  libblosc2-dev \
  libboost-dev \
  libceres-dev \
  libconcurrentqueue-dev \
  libcurl4-openssl-dev \
  libeigen3-dev \
  libjpeg-dev \
  liblz4-dev \
  libopencv-contrib-dev \
  libopencv-dev \
  libpng-dev \
  libsuitesparse-dev \
  libtiff-dev \
  libzstd-dev \
  ninja-build \
  nlohmann-json3-dev \
  pkg-config \
  qt6-base-dev \
  zlib1g-dev

if ! command -v uv >/dev/null 2>&1; then
  echo "[bootstrap] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

if [[ ! -d "$VILLA_DIR/.git" ]]; then
  echo "[bootstrap] Cloning $VILLA_REPO into $VILLA_DIR..."
  git clone --filter=blob:none "$VILLA_REPO" "$VILLA_DIR"
else
  echo "[bootstrap] Updating existing repo at $VILLA_DIR..."
  git -C "$VILLA_DIR" fetch --all --tags --quiet
fi

if [[ -n "$VILLA_COMMIT" ]]; then
  echo "[bootstrap] Checking out pinned commit $VILLA_COMMIT..."
  git -C "$VILLA_DIR" checkout --quiet "$VILLA_COMMIT"
fi

echo "[bootstrap] Syncing vesuvius environment (Python 3.14, --extra models --extra tests)..."
cd "$VILLA_DIR/vesuvius"
WHEEL_INSTALL_OK=0
if [[ -n "$WHEEL_CACHE_REPO" ]]; then
  echo "[bootstrap] Attempting fast wheel-cache install from HF repo $WHEEL_CACHE_REPO..."
  WHEEL_TMP="/tmp/vesuvius_wheels"
  rm -rf "$WHEEL_TMP"
  mkdir -p "$WHEEL_TMP"
  if python3 - "$WHEEL_CACHE_REPO" "$WHEEL_TMP" <<'PY'
import os, sys, urllib.request
from pathlib import Path

repo_id, out_dir = sys.argv[1], Path(sys.argv[2])
token = os.environ.get("HF_TOKEN", "").strip()
wheels = [
    "volume_cartographer-3.0.3-cp314-cp314-linux_x86_64.whl",
    "vc_object_store-0.1.0-cp314-cp314-linux_x86_64.whl",
    "vc_reader-0.1.0-cp314-cp314-linux_x86_64.whl",
]
headers = {"Authorization": f"Bearer {token}"} if token else {}
for name in wheels:
    url = f"https://huggingface.co/{repo_id}/resolve/main/wheels/py314_cu130_x86_64/{name}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    (out_dir / name).write_bytes(data)
    print(f"[bootstrap] Downloaded cached wheel: {name} ({len(data)/1e6:.1f} MB)")
PY
  then
    if uv venv --python 3.14 .venv --clear && \
       uv pip install --python .venv/bin/python \
         "$WHEEL_TMP"/volume_cartographer-*.whl \
         "$WHEEL_TMP"/vc_object_store-*.whl \
         "$WHEEL_TMP"/vc_reader-*.whl \
         -e ../gpu_manager \
         --no-sources -e ".[models,tests]"; then
      WHEEL_INSTALL_OK=1
      echo "[bootstrap] Fast pre-compiled wheel install succeeded!"
    else
      echo "[bootstrap] WARN: Fast wheel install failed; falling back to full source uv sync..."
    fi
  else
    echo "[bootstrap] WARN: Could not fetch cached wheels from $WHEEL_CACHE_REPO; falling back to full source uv sync..."
  fi
  rm -rf "$WHEEL_TMP"
fi

if [[ "$WHEEL_INSTALL_OK" -ne 1 ]]; then
  uv sync --extra models --extra tests
fi

echo "[bootstrap] Verifying CUDA, vesuvius, and vc_reader imports..."
uv run --no-sync python -c "
import torch, vesuvius, vc_reader
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('vesuvius:', getattr(vesuvius, '__file__', 'ok'))
print('vc_reader:', getattr(vc_reader, '__file__', 'ok'))
"
echo "[bootstrap] Complete."
