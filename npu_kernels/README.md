# Helios XDNA2 NPU kernels (`npu2`, Strix Halo 4x8 AIE-ML v2)

This directory contains precompiled `.xclbin` and `.insts.bin` kernel artifacts under `build/`, plus the scripts used to rebuild them offline with AMD's open-source `mlir-aie` / `IRON` toolchain and `llvm-aie` (`peano`).

## Hardware soak check

```bash
# 1. Build the Helios runtime image
docker build -t helios:main .

# 2. Verify host GPU fabric clock is pinned at 2000 MHz before concurrent GPU+NPU load
cat /sys/class/drm/card1/device/power_dpm_force_performance_level
cat /sys/class/drm/card1/device/pp_dpm_fclk

# 3. Run the NPU GEMM soak check
docker run --rm \
  --device /dev/kfd --device /dev/dri --device /dev/accel/accel0 \
  --group-add video --group-add 991 \
  --ipc=host --ulimit memlock=-1:-1 \
  -v ./models:/models:ro \
  -v /sys:/host/sys:ro \
  helios:main \
  --npu-models qwen3-embedding-0.6b \
  --npu-soak 200
```
