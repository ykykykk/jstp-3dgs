#!/usr/bin/env bash
set -euo pipefail

WHEELHOUSE_DIR="${1:-}"

echo "[setup_colab] Inspecting PyTorch / CUDA / GPU runtime..."
INFO_LINE="$(python3 - <<'PY'
import sys
import torch

py_tag = f"{sys.version_info.major}{sys.version_info.minor}"
parts = torch.__version__.split("+")[0].split(".")
pt_tag = f"pt{parts[0]}{parts[1]}"
cu_raw = (torch.version.cuda or "").replace(".", "")
cu_tag = f"cu{cu_raw[:3]}" if len(cu_raw) >= 3 else ""
tag = f"{pt_tag}{cu_tag}" if cu_tag else ""
arch = ""
if torch.cuda.is_available():
    maj, min_ = torch.cuda.get_device_capability(0)
    arch = f"{maj}.{min_}"
print(f"{py_tag}|{torch.__version__}|{torch.version.cuda or 'cpu'}|{tag}|{arch}")
PY
)"
IFS='|' read -r PY_TAG TORCH_VER CUDA_VER GSPLAT_TAG GPU_ARCH <<< "$INFO_LINE"
echo "[setup_colab] python=3.${PY_TAG} torch=${TORCH_VER} cuda=${CUDA_VER} wheel_tag=${GSPLAT_TAG:-none} sm=${GPU_ARCH:-none}"

echo "[setup_colab] Installing lightweight build/runtime helpers without touching torch..."
python3 -m pip install -q --upgrade-strategy only-if-needed setuptools wheel ninja packaging jaxtyping rich pillow numpy

if python3 -c "import gsplat" >/dev/null 2>&1; then
  VER="$(python3 -c "import importlib.metadata; print(importlib.metadata.version('gsplat'))" 2>/dev/null || echo "installed")"
  echo "[setup_colab] gsplat already available (${VER})."
  exit 0
fi

if [ "$CUDA_VER" = "cpu" ] || [ -z "$GPU_ARCH" ]; then
  echo "[setup_colab] WARNING: No CUDA GPU detected; skipping gsplat install (torch_tile will be used)."
  exit 0
fi

SM_CLEAN="${GPU_ARCH//./}"
if [ -n "$WHEELHOUSE_DIR" ]; then
  PREBUILT_DIR="${WHEELHOUSE_DIR}/${GSPLAT_TAG:-unknown}_py${PY_TAG}"
  SRC_CACHE_DIR="${WHEELHOUSE_DIR}/${GSPLAT_TAG:-unknown}_py${PY_TAG}_sm${SM_CLEAN}"
  mkdir -p "$PREBUILT_DIR" "$SRC_CACHE_DIR"
else
  PREBUILT_DIR="/tmp/jstp_wheels_prebuilt"
  SRC_CACHE_DIR="/tmp/jstp_wheels_src"
  mkdir -p "$PREBUILT_DIR" "$SRC_CACHE_DIR"
fi

# Priority (a): cached wheel in Drive wheelhouse (target-SM build or matching prebuilt)
install_from_dir() {
  local dir="$1"
  shopt -s nullglob
  local whls=("$dir"/gsplat-*.whl)
  shopt -u nullglob
  if [ ${#whls[@]} -gt 0 ]; then
    echo "[setup_colab] Installing cached wheel: ${whls[0]}"
    python3 -m pip install -q --no-deps "${whls[0]}"
    return 0
  fi
  return 1
}

if install_from_dir "$SRC_CACHE_DIR" || install_from_dir "$PREBUILT_DIR"; then
  if python3 -c "import gsplat" >/dev/null 2>&1; then
    VER="$(python3 -c "import importlib.metadata; print(importlib.metadata.version('gsplat'))" 2>/dev/null || echo "cached")"
    echo "[setup_colab] gsplat ready from wheelhouse cache (${VER})."
    exit 0
  fi
fi

# Priority (b): official gsplat prebuilt wheel matching pt{MAJ}{MIN}cu{MAJ}{MIN}
if [ -n "$GSPLAT_TAG" ]; then
  WHL_INDEX="https://docs.gsplat.studio/whl/${GSPLAT_TAG}"
  echo "[setup_colab] Trying prebuilt gsplat wheel from ${WHL_INDEX} ..."
  if python3 -m pip download -q --no-deps -d "$PREBUILT_DIR" --index-url "$WHL_INDEX" gsplat >/dev/null 2>&1; then
    if install_from_dir "$PREBUILT_DIR" && python3 -c "import gsplat" >/dev/null 2>&1; then
      VER="$(python3 -c "import importlib.metadata; print(importlib.metadata.version('gsplat'))" 2>/dev/null || echo "prebuilt")"
      echo "[setup_colab] Installed prebuilt gsplat wheel (${VER}) and cached in ${PREBUILT_DIR}."
      exit 0
    fi
  else
    rm -f "$PREBUILT_DIR"/gsplat-* 2>/dev/null || true
    echo "[setup_colab] No matching prebuilt wheel at ${WHL_INDEX}; falling back to cached source build."
  fi
fi

# Priority (c): single-arch Linux CUDA wheel build (cached to Drive for instant reuse)
export TORCH_CUDA_ARCH_LIST="${GPU_ARCH}"
export MAX_JOBS="$(nproc 2>/dev/null || echo 4)"
echo "[setup_colab] Building gsplat wheel for sm_${SM_CLEAN} with MAX_JOBS=${MAX_JOBS}..."
if python3 -m pip wheel --no-deps --no-build-isolation -w "$SRC_CACHE_DIR" gsplat; then
  if install_from_dir "$SRC_CACHE_DIR" && python3 -c "import gsplat" >/dev/null 2>&1; then
    VER="$(python3 -c "import importlib.metadata; print(importlib.metadata.version('gsplat'))" 2>/dev/null || echo "built")"
    echo "[setup_colab] Built & cached gsplat (${VER}) at ${SRC_CACHE_DIR}."
    exit 0
  fi
fi

echo "[setup_colab] WARNING: gsplat could not be installed; continuing with pure-PyTorch torch_tile fallback."
exit 0
