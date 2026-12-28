BACKEND ?= hip
HIPCC ?= /opt/rocm/bin/hipcc
ICPX  ?= icpx
CXX   ?= g++
USE_XRT ?= 0
USE_INTEL_NPU ?= 0
XRT_DIR ?= /usr

NPU_HDRS = src/npu/fabric_guard.hpp src/npu/npu_device.hpp src/npu/npu_pool.hpp src/npu/xdna_engine.hpp src/npu/npu_scheduler.hpp src/npu/safetensors.hpp src/npu/model_qwen3.hpp src/npu/model_qwen35.hpp src/npu/model_asr.hpp src/npu/model_cohere_asr.hpp src/npu/model_diarize.hpp src/npu/model_tts.hpp src/npu/model_flux2.hpp src/npu/npu_manager.hpp src/npu/npu_supervisor.hpp

OFFLOAD_HDRS = src/io_uring_lite.hpp src/ple_cache.hpp src/moe_cache.hpp src/prefix_disk_cache.hpp src/speculative_policy.hpp src/json_schema_constraint.hpp src/paged_kv.hpp src/sampling_utils.hpp src/lora.hpp src/dflash.hpp
HUB_HDRS = src/anthropic_compat.hpp src/ollama_compat.hpp src/gguf_tokenizer_cache.hpp src/realtime_ws.hpp src/model_puller.hpp src/observability.hpp src/batch_manager.hpp src/bench_runner.hpp src/response_cache.hpp src/openapi_docs.hpp src/log_ring.hpp src/http_proxy.hpp src/config_store.hpp src/model_orchestrator.hpp src/sys_telemetry.hpp src/web_assets.hpp src/auth_audit.hpp src/admin_api.hpp

ifeq ($(BACKEND),sycl)
AOT_TARGET ?= ptl
CXXFLAGS = -fsycl -fsycl-targets=spir64_gen -Xs "-device $(AOT_TARGET) -options -ze-opt-large-register-file" -O3 -ffp-model=precise -std=c++20 -mavx2 -mfma -mavxvnni -DHALO_USE_ZLIB -Isrc
LDFLAGS  = -qmkl -lz -lpthread
ifeq ($(USE_INTEL_NPU),1)
CXXFLAGS += -DHALO_USE_INTEL_NPU -I/usr/include/openvino
LDFLAGS  += -lze_loader -lopenvino
endif
TARGET_BIN ?= helios-sycl
all: $(TARGET_BIN)
$(TARGET_BIN): src/engine_sycl.cpp src/sycl_runtime.hpp src/kernels_sycl.hpp src/decode_simd16_sycl.hpp src/wmma_sycl.hpp src/vision_sycl.hpp src/mirage_vocab.hpp src/mirage_common.hpp src/mirage_sycl.hpp src/repack_cache.hpp src/gguf.hpp src/tokenizer.hpp src/server.hpp $(OFFLOAD_HDRS) $(NPU_HDRS) $(HUB_HDRS)
	$(ICPX) $(CXXFLAGS) src/engine_sycl.cpp -o $(TARGET_BIN) $(LDFLAGS)
else
CXXFLAGS = -O3 -std=c++20 --offload-arch=gfx1151 -I/opt/rocm/include
LDFLAGS  = -L/opt/rocm/lib -lrocblas -lpthread
ifeq ($(USE_XRT),1)
CXXFLAGS += -DHALO_USE_XRT -DHALO_USE_ZLIB -mavx512f -mavx512bw -mavx512vl -mavx512bf16 -mfma -I$(XRT_DIR)/include -I/opt/xilinx/xrt/include
LDFLAGS  += -L$(XRT_DIR)/lib -L$(XRT_DIR)/lib/x86_64-linux-gnu -L/opt/xilinx/xrt/lib -lxrt_coreutil -lz
endif
all: helios
helios: src/engine.hip src/kernels.cuh src/wmma_kernels.cuh src/vision.cuh src/mirage_vocab.hpp src/mirage_common.hpp src/mirage_hip.cuh src/gguf.hpp src/tokenizer.hpp src/server.hpp $(OFFLOAD_HDRS) $(NPU_HDRS) $(HUB_HDRS)
	$(HIPCC) $(CXXFLAGS) src/engine.hip -o helios $(LDFLAGS)
endif

ui:
	cd web && npm install --no-audit --no-fund && npm run build
	python3 tools/embed_ui.py web/dist src/web_assets.hpp

test-npu: tests/test_npu_phase0.cpp src/server.hpp src/gguf.hpp src/tokenizer.hpp $(OFFLOAD_HDRS) $(NPU_HDRS) $(HUB_HDRS)
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Isrc tests/test_npu_phase0.cpp -o tests/test_npu_phase0 -lpthread
	./tests/test_npu_phase0

clean:
	rm -f helios helios-sycl halo-qwen4 tests/test_npu_phase0
