#!/usr/bin/env bash
# Build a single Linux cp312-abi3 wheel for `vesuvius_fast` compatible with Python 3.12–3.14+
# (including Google Colab Tier-2 Python 3.14) for caching in our private HF wheel repo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/dist/vesuvius_fast}"

if ! command -v cargo >/dev/null 2>&1; then
  echo "[vesuvius_fast] Installing rustup minimal toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$PATH"

if ! command -v maturin >/dev/null 2>&1; then
  echo "[vesuvius_fast] Installing maturin via uv/pip..."
  if command -v uv >/dev/null 2>&1; then
    uv tool install maturin || python3 -m pip install --user "maturin>=1.7"
    export PATH="$HOME/.local/bin:$PATH"
  else
    python3 -m pip install --user "maturin>=1.7"
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

mkdir -p "$OUT_DIR"
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
maturin build --release \
  --manifest-path "$REPO_ROOT/crates/vesuvius_fast/Cargo.toml" \
  --out "$OUT_DIR"

echo "[vesuvius_fast] Built wheels in $OUT_DIR:"
ls -lh "$OUT_DIR"/vesuvius_fast-*.whl
