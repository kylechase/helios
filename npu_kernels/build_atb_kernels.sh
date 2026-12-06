#!/usr/bin/env bash
# Build XDNA2 (npu2, 4x8 = 32-core Strix Halo) Asymmetric Tile Buffering (ATB)
# mixed BF16/BFP16ebs8 GEMM kernels (m=128, k=64, n=128, rho=4, ~20.8 TFLOPS!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/build}"
MLIR_AIE_DIR="${MLIR_AIE_DIR:-/opt/mlir-aie}"

export PATH="/opt/iron-venv/bin:/opt/iron-venv/lib/python3.12/site-packages/mlir_aie/bin:/opt/iron-venv/lib/python3.12/site-packages/llvm-aie/bin:${PATH}"
export PEANO_INSTALL_DIR="${PEANO_INSTALL_DIR:-/opt/iron-venv/lib/python3.12/site-packages/llvm-aie}"

ATB_SRC="${MLIR_AIE_DIR}/programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering/config1"
WORK_DIR="/tmp/halo_atb_c1"
rm -rf "${WORK_DIR}"
cp -r "${ATB_SRC}" "${WORK_DIR}"

python3 - << 'PY'
p = "/tmp/halo_atb_c1/n32_core.py"
s = open(p).read()
s = s.replace(
    '_AIE_KERNELS_INC = Path(__file__).resolve().parents[5] / "aie_kernels"',
    '_AIE_KERNELS_INC = Path("/opt/mlir-aie/aie_kernels")',
)
# Generalize the 4-slot rotating pipeline using IRON's clean TaskGroup.pipelined
# so any num_groups >= 1 compiles cleanly with zero BD-reuse warnings!
old_seq = """        slots: list[TaskGroup | None] = [None] * tb_max_n_rows

        def finish_slot(idx: int):
            slot = slots[idx]
            assert slot is not None
            slot.finish()

        for group_idx in range(num_groups):
            slot_idx = group_idx % tb_max_n_rows
            tg = TaskGroup()
            slots[slot_idx] = tg

            a_base_idx = (group_idx // num_col_tile) * n_aie_rows
            for row in range(n_aie_rows):
                A_prods[row].fill(
                    a,
                    tap=A_taps[a_base_idx + row],
                    group=tg,
                    wait=False,
                )
            b_base_idx = (group_idx % num_col_tile) * n_aie_cols
            for col in range(n_aie_cols):
                B_prods[col].fill(
                    b,
                    tap=B_taps[b_base_idx + col],
                    group=tg,
                    wait=False,
                )
            for col in range(n_aie_cols):
                C_conses[col].drain(
                    c,
                    tap=C_taps[group_idx // num_col_tile, b_base_idx + col],
                    group=tg,
                    wait=True,
                )

            if slot_idx == 1 and group_idx != 1:
                finish_slot(2)
                finish_slot(3)
            if slot_idx == 3:
                finish_slot(0)
                finish_slot(1)

        # Drain the two slots still pending at the end of the rotation.
        finish_slot(2)
        finish_slot(3)"""

new_seq = """        depth = min(tb_max_n_rows, num_groups)
        for group_idx, tg in TaskGroup.pipelined(num_groups, depth=depth):
            a_base_idx = (group_idx // num_col_tile) * n_aie_rows
            for row in range(n_aie_rows):
                A_prods[row].fill(
                    a,
                    tap=A_taps[a_base_idx + row],
                    group=tg,
                    wait=False,
                )
            b_base_idx = (group_idx % num_col_tile) * n_aie_cols
            for col in range(n_aie_cols):
                B_prods[col].fill(
                    b,
                    tap=B_taps[b_base_idx + col],
                    group=tg,
                    wait=False,
                )
            for col in range(n_aie_cols):
                C_conses[col].drain(
                    c,
                    tap=C_taps[group_idx // num_col_tile, b_base_idx + col],
                    group=tg,
                    wait=True,
                )"""

assert old_seq in s, "old_seq not found in n32_core.py"
s = s.replace(old_seq, new_seq)
open(p, "w").write(s)
PY

mkdir -p "${OUT_DIR}"

build_atb() {
    local M="$1" K="$2" N="$3"
    local xcl="${OUT_DIR}/gemm_atb_${M}x${K}x${N}.xclbin"
    local ins="${OUT_DIR}/gemm_atb_${M}x${K}x${N}.insts.bin"
    if [[ -f "${xcl}" && -f "${ins}" && "${FORCE_REBUILD:-0}" != "1" ]]; then
        echo "[halo-npu-atb] Skipping existing ${M}x${K}x${N}"
        return 0
    fi
    echo "[halo-npu-atb] Building ATB BF16xBFP16ebs8 (${M}x${K}x${N})..."
    python3 "${WORK_DIR}/n32_core.py" --dev npu2 -M "${M}" -K "${K}" -N "${N}" \
        --xclbin-path="${xcl}" --insts-path="${ins}"
    rm -rf "${OUT_DIR}/gemm_atb_${M}x${K}x${N}.prj"
    ls -lh "${xcl}" "${ins}"
}

build_atb 512  1024 1024
build_atb 1024 1024 1024
build_atb 512  3072 3072
build_atb 1024 3072 3072

rm -rf "${WORK_DIR}"
echo "[halo-npu-atb] All ATB kernels built cleanly."
