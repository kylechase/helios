HIPCC ?= /opt/rocm/bin/hipcc
CXX   ?= g++
USE_XRT ?= 0
XRT_DIR ?= /usr

CXXFLAGS = -O3 -std=c++20 --offload-arch=gfx1151 -I/opt/rocm/include
LDFLAGS  = -L/opt/rocm/lib -lrocblas -lpthread

ifeq ($(USE_XRT),1)
CXXFLAGS += -DHALO_USE_XRT -DHALO_USE_ZLIB -mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mfma -I$(XRT_DIR)/include -I/opt/xilinx/xrt/include
LDFLAGS  += -L$(XRT_DIR)/lib -L$(XRT_DIR)/lib/x86_64-linux-gnu -L/opt/xilinx/xrt/lib -lxrt_coreutil -lz
endif

NPU_HDRS = src/npu/fabric_guard.hpp src/npu/npu_device.hpp src/npu/npu_pool.hpp src/npu/xdna_engine.hpp src/npu/npu_scheduler.hpp src/npu/safetensors.hpp src/npu/model_qwen3.hpp src/npu/model_qwen35.hpp src/npu/model_asr.hpp src/npu/model_tts.hpp src/npu/model_flux2.hpp src/npu/npu_manager.hpp src/npu/npu_supervisor.hpp

OFFLOAD_HDRS = src/io_uring_lite.hpp src/ple_cache.hpp src/moe_cache.hpp src/prefix_disk_cache.hpp src/speculative_policy.hpp src/json_schema_constraint.hpp src/sampling_utils.hpp src/lora.hpp

all: helios

helios: src/engine.hip src/kernels.cuh src/wmma_kernels.cuh src/vision.cuh src/gguf.hpp src/tokenizer.hpp src/server.hpp $(OFFLOAD_HDRS) $(NPU_HDRS)
	$(HIPCC) $(CXXFLAGS) src/engine.hip -o helios $(LDFLAGS)

test-npu: tests/test_npu_phase0.cpp src/server.hpp src/gguf.hpp src/tokenizer.hpp $(OFFLOAD_HDRS) $(NPU_HDRS)
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Isrc tests/test_npu_phase0.cpp -o tests/test_npu_phase0 -lpthread
	./tests/test_npu_phase0

clean:
	rm -f helios halo-qwen4 tests/test_npu_phase0
