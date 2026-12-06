#!/usr/bin/env bash
# Build XDNA2 (npu2, 4x8 = 32-core Strix Halo) BFP16-emulated BF16 GEMM kernels
# using AMD mlir-aie v1.4.5 + llvm-aie (Peano).
#
# Usage:
#   ./build_kernels.sh soak      # Phase 0: 512x1024x1024 soak/TFLOPS benchmark kernel
#   ./build_kernels.sh qwen3     # Phase 1: all 5 Qwen3-0.6B (embed + reranker) GEMM shapes
#   ./build_kernels.sh all       # Both soak + qwen3
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
MLIR_AIE_DIR="${MLIR_AIE_DIR:-/opt/mlir-aie}"
TARGET="${1:-soak}"

export PATH="/opt/iron-venv/bin:/opt/iron-venv/lib/python3.12/site-packages/mlir_aie/bin:/opt/iron-venv/lib/python3.12/site-packages/llvm-aie/bin:${PATH}"
export PEANO_INSTALL_DIR="${PEANO_INSTALL_DIR:-/opt/iron-venv/lib/python3.12/site-packages/llvm-aie}"

WHOLE_ARRAY_PY="${MLIR_AIE_DIR}/programming_examples/basic/matrix_multiplication/whole_array/whole_array.py"
if [[ ! -f "${WHOLE_ARRAY_PY}" ]]; then
    echo "[halo-npu-kernels] ERROR: whole_array.py not found at ${WHOLE_ARRAY_PY}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

build_gemm() {
    local M="$1" K="$2" N="$3" mt="$4" kt="$5" nt="$6"
    local xcl="${OUT_DIR}/gemm_bf16_${M}x${K}x${N}.xclbin"
    local ins="${OUT_DIR}/gemm_bf16_${M}x${K}x${N}.insts.bin"
    if [[ -f "${xcl}" && -f "${ins}" && "${FORCE_REBUILD:-0}" != "1" ]]; then
        echo "[halo-npu-kernels] Skipping existing ${M}x${K}x${N}"
        return 0
    fi
    echo "[halo-npu-kernels] Building XDNA2 npu2 4x8 BFP16 GEMM (${M}x${K}x${N}, tile=${mt}x${kt}x${nt})..."
    python3 "${WHOLE_ARRAY_PY}" \
        --dev npu2 \
        -M "${M}" -K "${K}" -N "${N}" \
        -m "${mt}" -k "${kt}" -n "${nt}" \
        --n-aie-cols 8 \
        --b-col-maj 0 --c-col-maj 0 \
        --dtype_in bf16 --dtype_out bf16 \
        --use-chess 0 --emulate-bf16-mmul-with-bfp16 1 \
        --xclbin-path="${xcl}" \
        --insts-path="${ins}"
    rm -rf "${OUT_DIR}/gemm_bf16_${M}x${K}x${N}.prj"
    ls -lh "${xcl}" "${ins}"
}

case "${TARGET}" in
    soak)
        build_gemm 512 1024 1024 64 64 64
        ;;
    qwen3)
        # All 5 unique (K, N) projection shapes for Qwen3-0.6B (embed + reranker + ASR decoder)
        # M=128 (m=32) for short queries/sentences, M=256 (m=64) for long chunks/documents
        for pair in "1024 2048" "1024 1024" "2048 1024" "1024 3072" "3072 1024"; do
            read -r K N <<< "${pair}"
            build_gemm 128 "${K}" "${N}" 32 64 64
            build_gemm 256 "${K}" "${N}" 64 64 64
        done
        ;;
    all)
        build_gemm 512 1024 1024 64 64 64
        for pair in "1024 2048" "1024 1024" "2048 1024" "1024 3072" "3072 1024"; do
            read -r K N <<< "${pair}"
            build_gemm 128 "${K}" "${N}" 32 64 64
            build_gemm 256 "${K}" "${N}" 64 64 64
        done
        ;;
    *)
        echo "Usage: $0 [soak|qwen3|all]" >&2
        exit 2
        ;;
esac

echo "[halo-npu-kernels] Target '${TARGET}' build complete."
