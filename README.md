# Helios

Helios is a HIP/ROCm inference server built for AMD Strix Halo (`gfx1151`).  It runs Qwen4-35B-A3B (MoE + 20.5B Engram + Vision) on the GPU and can run seven open-source supporting models concurrently on the XDNA2 NPU from a single container image (`helios:main`).

## Requirements

- AMD Strix Halo (`gfx1151`) with ROCm kernel driver (`/dev/kfd`, `/dev/dri`)
- Docker with Compose
- `/dev/accel/accel0` and `/sys:/host/sys` if enabling XDNA2 NPU models

When running GPU and NPU workloads together on Strix Halo, set `HELIOS_NPU_PIN_FCLK=1` so Helios pins the GPU fabric clock (`pp_dpm_fclk`) to 2000 MHz before opening the NPU.  Leaving the fabric clock unlocked under concurrent GPU and NPU load can hang the host.

## Quick start

Pull a prebuilt release image from GHCR (published automatically on `v*` git tags):

```bash
# AMD Strix Halo (ROCm + XDNA2 NPU)
docker pull ghcr.io/kylechase/helios:latest

# Intel Panther Lake (Arc B390 SYCL + NPU 5)
docker pull ghcr.io/kylechase/helios:intel
```

Or build locally:

```bash
docker build -t helios:main .
```

Example `compose.yml`:

```yaml
services:
  helios:
    image: helios:main
    container_name: helios
    ports:
      - "8096:8096"
    environment:
      HELIOS_QUANT_PROFILE: "q4"
      HELIOS_REASONING_EFFORT: "low"
      HELIOS_PLE_MODE: "nvme"
      HELIOS_PLE_CACHE_MB: "512"
      HELIOS_CACHE_DISK: "/cache/prefix"
      HELIOS_CACHE_DISK_GB: "64"
      HELIOS_NPU_MODELS: "all"
      HELIOS_NPU_TTL: "default=5m:lazy,qwen3-embedding-0.6b=0:eager"
      HELIOS_NPU_PIN_FCLK: "1"
    command:
      - "--serve"
      - "--host"
      - "0.0.0.0"
      - "--port"
      - "8096"
      - "--ctx"
      - "262144"
      - "--alias"
      - "helios"
      - "--model"
      - "/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
      - "--ple"
      - "/models/unsloth/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
      - "--mmproj"
      - "/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf"
    volumes:
      - ./models:/models:ro
      - ./npu_models:/models/npu:ro
      - ./prefix_cache:/cache/prefix
      - /sys:/host/sys
    devices:
      - /dev/kfd
      - /dev/dri
      - /dev/accel/accel0
    group_add: ["44", "991"]
    security_opt:
      - seccomp:unconfined
    ipc: host
    ulimits:
      memlock: -1
```

To run GPU-only, remove `/dev/accel/accel0`, `/sys:/host/sys`, and the `HELIOS_NPU_*` variables.

## Models

Every model comes from Hugging Face.  All but one are used exactly as published; the `qwen3-reranker-0.6b` GGUF is converted locally with the vendored llama.cpp converter in [`tools/llama.cpp/`](tools/llama.cpp/README.md).  The commands below download into `./models` (mount at `/models`) and `./npu_models` (mount at `/models/npu`).  On the reference `fwd-kyle` deployment these are `~/compose/llama-swap/models` and `~/git/helios/npu_models`.

### GPU models

| Model | Source repo | Files | How it's prepared |
|---|---|---|---|
| Qwen4-35B-A3B LLM | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-Q4_K_XL/*` (2 shards), `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `mmproj-BF16.gguf` | Downloaded as-is.  Repacked into Strix Halo Q4/Q8 layouts at startup. |
| Cactus Mirage 54.1M vision | `Cactus-Compute/mirage` | `mirage.safetensors`, `config.json` | Downloaded as-is. |

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir ./models/unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" "mmproj-BF16.gguf"
hf download Cactus-Compute/mirage mirage.safetensors config.json --local-dir ./models/cactus-mirage
```

The Qwen4 LLM is optional: pass `--model none` to run Mirage on its own.  In `nvme` PLE mode the 21.8 GB Engram table stays on disk behind a 512 MiB `io_uring` `O_DIRECT` row cache instead of sitting in RAM.  Mirage (`--mirage-weights`) runs all 583 tensors natively on GPU (HIP or SYCL) with the SentencePiece vocabulary embedded.

### NPU models

Embedded NPU models load from `/models/npu/<model-id>/` (override with `--npu-dir`) when listed in `HELIOS_NPU_MODELS`.  Some also have a fallback path under `/models/`.

| Model ID | Endpoint | Source repo | Files used | How it's prepared |
|---|---|---|---|---|
| `qwen3-embedding-0.6b` | `POST /v1/embeddings` | `Qwen/Qwen3-Embedding-0.6B-GGUF` | `Qwen3-Embedding-0.6B-f16.gguf` | Downloaded as-is (Qwen's official GGUF).  Can also sit in the fallback path `/models/Qwen/Qwen3-Embedding-0.6B-GGUF/`. |
| `qwen3-reranker-0.6b` | `POST /v1/rerank` | `Qwen/Qwen3-Reranker-0.6B` | `qwen3-reranker-0.6b-q8_0.gguf` | **Converted locally.**  Qwen publishes no reranker GGUF, so we convert the safetensors to Q8_0 with `tools/llama.cpp/convert_hf_to_gguf.py` (llama.cpp `b8763`), which also writes the `yes`/`no` classifier head (`cls.output.weight`) and `pooling_type = rank`. |
| `decider-0.8b` | `POST /v1/systemone` | `mradermacher/decider-0.8b-GGUF` (quant of `Mapika/decider-0.8b`) | `decider-0.8b.Q8_0.gguf` | Downloaded as-is.  `Mapika/decider-0.8b` ships safetensors only; llama.cpp `b8763` can't convert it (unrecognized `qwen35` BPE pre-tokenizer), so we use mradermacher's Q8_0. |
| `qwen3.5-2b` | `POST /v1/chat/completions` | `unsloth/Qwen3.5-2B-GGUF` (quant of `Qwen/Qwen3.5-2B`) | `Qwen3.5-2B-Q8_0.gguf` | Downloaded as-is. |
| `qwen3-asr-0.6b` | `POST /v1/audio/transcriptions` | `Qwen/Qwen3-ASR-0.6B` | `model.safetensors`, `config.json`, tokenizer files | Downloaded as-is. |
| `qwen3-tts` | `POST /v1/audio/speech` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `model.safetensors`, `speech_tokenizer/*`, `config.json`, tokenizer files | Downloaded as-is.  The 1.7B CustomVoice/Base variants also load, from `/models/npu/qwen3-tts-1.7b/` or `/models/Qwen/<repo>/`. |
| `flux2-klein-4b` | `POST /v1/images/generations` | `black-forest-labs/FLUX.2-klein-4B` + `madebyollin/taef2` | Diffusers layout (`transformer/`, `text_encoder/`, `tokenizer/`, `vae/`, `scheduler/`, `model_index.json`) + `taef2.safetensors` | Downloaded as-is.  The tiny `taef2` latent decoder goes in the root of the FLUX directory. |

```bash
NPU=./npu_models

# Downloaded as-is
hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-f16.gguf --local-dir $NPU/qwen3-embedding-0.6b
hf download mradermacher/decider-0.8b-GGUF decider-0.8b.Q8_0.gguf --local-dir $NPU/decider-0.8b
hf download unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q8_0.gguf --local-dir $NPU/qwen3.5-2b
hf download Qwen/Qwen3-ASR-0.6B --local-dir $NPU/qwen3-asr-0.6b
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir $NPU/qwen3-tts
hf download black-forest-labs/FLUX.2-klein-4B --local-dir $NPU/flux2-klein-4b \
  --include "model_index.json" "scheduler/*" "transformer/*" "text_encoder/*" "tokenizer/*" "vae/*"
hf download madebyollin/taef2 taef2.safetensors --local-dir $NPU/flux2-klein-4b

# Converted locally: Qwen3-Reranker-0.6B safetensors -> Q8_0 GGUF
python3 -m venv .venv-convert
.venv-convert/bin/pip install -r tools/llama.cpp/requirements.txt huggingface_hub
.venv-convert/bin/hf download Qwen/Qwen3-Reranker-0.6B --local-dir /tmp/Qwen3-Reranker-0.6B
.venv-convert/bin/python tools/llama.cpp/convert_hf_to_gguf.py /tmp/Qwen3-Reranker-0.6B \
  --outtype q8_0 --outfile $NPU/qwen3-reranker-0.6b/qwen3-reranker-0.6b-q8_0.gguf
```

Keep the download directory named `Qwen3-Reranker-0.6B`: the converter derives `general.name` and the size label from it.  A rerun reproduces all 311 tensors of the deployed reranker GGUF byte for byte.  Only a few metadata keys differ (the deployed file has no `general.sampling.*` keys or `sentence-transformers` tag), which doesn't affect inference.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat completions (streaming SSE, tool calling, vision, JSON Schema, logprobs) |
| `POST /v1/completions` | Raw text completions (`echo`, `logprobs`, `stop`, streaming SSE) |
| `POST /v1/responses` | OpenAI Responses API (`input`, `instructions`, `tools`, `text.format`, SSE) |
| `POST /v1/embeddings` | Text embeddings on XDNA2 NPU |
| `POST /v1/rerank` | Document reranking on XDNA2 NPU |
| `POST /v1/systemone` | Structured classification and scoring on XDNA2 NPU |
| `POST /v1/audio/transcriptions` | Speech-to-text (WAV multipart upload) |
| `POST /v1/audio/speech` | Text-to-speech (`wav` or `pcm` at 24 kHz, `voice`, `language`, `speed`) |
| `GET /v1/audio/voices` | Available TTS voice IDs |
| `POST /v1/images/generations` | Image generation (`b64_json` PNG) |
| `POST /v1/vision/infer` | Cactus Mirage 54.1M (all 583 tensors on GPU): object detection, 128×128 instance masks, batched CTC Latin OCR, zero-shot `name_head` watch-list classification, and 8-layer Scene-Graph decoding with 1-layer MTP speculative decoding (raw JPEG/PNG or JSON) |
| `POST /v1/vision/infer_batch` | Multi-camera batched Cactus Mirage 54.1M vision inference (binary framed or JSON) |
| `GET /v1/loras` | Loaded LoRA adapters |
| `GET /v1/models` | Active GPU and NPU models |
| `GET /v1/memory` | Process RSS, cache stats, and NPU state |
| `GET /metrics` | Prometheus metrics (`text/plain; version=0.0.4`) |
| `GET /health` | Readiness check |

Text generation endpoints accept `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stop`, `logprobs`, `top_logprobs`, `seed`, `reasoning_effort` (`off`, `low`, `high`, `xhigh`), `response_format` (`json_object` or `json_schema`), and per-request `lora` / `lora_scale`.  Disconnected clients abort generation between prefill chunks and between decode steps, saving any partial prefix checkpoint above 64 tokens.

## Configuration

| Flag | Env var | Default | Notes |
|---|---|---|---|
| `--ctx` | `HELIOS_CTX` | `262144` | Context window size |
| `--alias` | - | `helios` | Model name returned on `/v1/models` |
| `--quant-profile` | `HELIOS_QUANT_PROFILE` | `q4` | `q4`, `hybrid`, or `q8` |
| `--reasoning-effort` | `HELIOS_REASONING_EFFORT` | `low` | Default Qwen4 effort (`off`, `low`, `high`, `xhigh`) |
| `--ple-mode` | `HELIOS_PLE_MODE` | `ram` | `ram`, `lazy`, or `nvme` (`io_uring` + `O_DIRECT`) |
| `--ple-cache-mb` | `HELIOS_PLE_CACHE_MB` | `512` | RAM row cache size for `nvme` PLE mode |
| `--cache-disk` | `HELIOS_CACHE_DISK` | off | Directory for persistent NVMe prefix checkpoints |
| `--cache-disk-gb` | `HELIOS_CACHE_DISK_GB` | `32` | Disk budget for prefix checkpoints |
| `--lora` | `HELIOS_LORA` | off | `path[:scale[:name]]`, PEFT safetensors or GGUF (repeatable) |
| `--npu-models` | `HELIOS_NPU_MODELS` | off | Comma-separated model IDs or `all` |
| `--npu-ttl` | `HELIOS_NPU_TTL` | pinned | `off`, `balanced`, `aggressive`, or per-model `id=300s:lazy` |
| `--npu-pin-fclk` | `HELIOS_NPU_PIN_FCLK` | `0` | Pin Strix Halo fabric clock to 2000 MHz |
| `--npu-isolated` | `HELIOS_NPU_ISOLATED` | `0` | Run NPU models in a supervised child worker process |
| `--mirage-weights` | `HELIOS_MIRAGE_WEIGHTS` | off | Path to Cactus Mirage 51.3M safetensors directory (enables `/v1/vision/infer*`, works standalone with `--model none` or alongside LLM) |
| `--mirage-describe` | - | off | Run single-image Cactus Mirage 51.3M inference and emit JSON (`--mirage-masks 0\|1`, `--mirage-ocr 0\|1`) |
| `--mirage-bench` | - | off | Benchmark native GPU Cactus Mirage 51.3M throughput across `B=1, 4, 8, 12` |

Persistent prefix caching automatically checkpoints both the system+tools boundary and completed prompts, so separate sessions sharing the same system prompt and tool definitions hit the NVMe cache on turn one.

## Benchmarks: Helios vs llama.cpp

Qwen4-35B-A3B on two machines, Helios in five configurations against llama.cpp running the same weights (Unsloth `UD-Q4_K_XL` + BF16 `mmproj`).  Measured 2026-12-09 at Helios commit `e4e53ae`.

| Machine | GPU | Memory | llama.cpp build |
|---|---|---|---|
| **Strix Halo**: Ryzen AI MAX+ 395 | Radeon 8060S (`gfx1151`), Helios HIP/ROCm | 128 GB LPDDR5X | Vulkan, commit `1579b02` |
| **Panther Lake**: Core Ultra X9 388H laptop | Arc B390 (Xe3), Helios SYCL/Level Zero | 64 GB LPDDR5X | Vulkan, commit `a4e5552db` |

The Helios configurations:

| Configuration | What changes |
|---|---|
| q4, Engram on NVMe | Default deployment. Weights repacked to Q4, the 21.8 GB Engram table read from NVMe through a 512 MiB `io_uring` cache. |
| q4, Engram in RAM | Same, with the Engram table pre-faulted into RAM. |
| hybrid, Engram on NVMe | Only MoE experts repacked to Q4; dense layers and LM head keep the GGUF's own quants. |
| q8, Engram on NVMe | Nothing repacked: every layer runs the GGUF's own quants from a pinned mapping of the file. |
| low-RAM (MoE on NVMe, 10 GB slab) | q4, with MoE experts paged from NVMe into a 10 GB slab. |

### Token generation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/llm-generation-dark.png">
  <img alt="Token generation in tokens per second for llama.cpp and each Helios configuration on both machines" src="docs/bench/llm-generation-light.png">
</picture>

### Prompt prefill and time to first token

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/llm-prefill-dark.png">
  <img alt="Prompt prefill throughput versus prompt length for each configuration" src="docs/bench/llm-prefill-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/llm-ttft-dark.png">
  <img alt="Time to first token versus prompt length, log scale" src="docs/bench/llm-ttft-light.png">
</picture>

### Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/llm-memory-dark.png">
  <img alt="Peak memory held by each server, split into GPU buffers, host memory and mapped files" src="docs/bench/llm-memory-light.png">
</picture>

Panther Lake memory figures are still to come: see [Known gaps](#known-gaps).

### Cactus Mirage image analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bench/mirage-dark.png">
  <img alt="Cactus Mirage throughput by batch size for detection, detection with masks, and scene-graph decoding on both machines" src="docs/bench/mirage-light.png">
</picture>

Helios runs all of Mirage on the GPU.  The figures are end to end (image decode, preprocessing, inference and postprocessing) on one COCO photo (`coco-231049.jpg`), median of three runs of 50 frames.  Scene-graph decoding is 337 tokens, with and without the 1-layer MTP draft head.

### All numbers

**Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S, 128 GB)**

| Configuration | Generation (tok/s) | Prefill 0.7K (tok/s) | Prefill 4.7K (tok/s) | Prefill 18.8K (tok/s) | Prefill 37.4K (tok/s) | TTFT 0.7K (s) | TTFT 4.7K (s) | TTFT 18.8K (s) | TTFT 37.4K (s) | Memory (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp | 53.1 | 740 | 1,057 | 972 | 844 | 0.88 | 4.47 | 19.30 | 44.34 | 44.0 (34.0 GPU + 1.9 host + 8.2 mapped) |
| Helios q4, Engram on NVMe | 79.6 | 2,370 | 3,063 | 2,938 | 2,902 | 0.28 | 1.55 | 6.35 | 12.89 | 40.9 (39.6 GPU + 1.1 host + 0.2 mapped) |
| Helios q4, Engram in RAM | 80.4 | 2,532 | 3,138 | 2,967 | 2,913 | 0.26 | 1.51 | 6.30 | 12.85 | 60.7 (39.6 GPU + 0.6 host + 20.5 mapped) |
| Helios hybrid, Engram on NVMe | 53.9 | 2,086 | 2,474 | 2,539 | 2,490 | 0.31 | 1.91 | 7.34 | 15.04 | 42.1 (40.8 GPU + 1.1 host + 0.2 mapped) |
| Helios q8, Engram on NVMe | 54.5 | 976 | 1,563 | 1,718 | 1,727 | 0.67 | 3.03 | 10.92 | 21.66 | 44.7 (20.7 GPU + 0.8 host + 23.2 mapped) |
| Helios low-RAM (MoE on NVMe, 10 GB slab) | 68.3 | 683 | 1,249 | 1,540 | 1,663 | 0.96 | 3.79 | 12.21 | 22.48 | 34.0 (22.8 GPU + 11.1 host + 0.2 mapped) |

**Panther Lake (Core Ultra X9 388H, Arc B390, 64 GB)**

| Configuration | Generation (tok/s) | Prefill 0.7K (tok/s) | Prefill 4.7K (tok/s) | Prefill 18.8K (tok/s) | Prefill 37.4K (tok/s) | TTFT 0.7K (s) | TTFT 4.7K (s) | TTFT 18.8K (s) | TTFT 37.4K (s) | Memory (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp | 20.5 | 398 | 517 | 485 | 416 | 1.66 | 9.17 | 38.41 | 89.89 | see Known gaps |
| Helios q4, Engram on NVMe | 35.1 | 674 | 981 | 990 | 965 | 0.97 | 4.84 | 18.95 | 38.81 | see Known gaps |
| Helios q4, Engram in RAM | not run: needs ~61 GB | | | | | | | | | |
| Helios hybrid, Engram on NVMe | failed: GPU page fault (bug) | | | | | | | | | |
| Helios q8, Engram on NVMe | not run: needs ~45 GB | | | | | | | | | |
| Helios low-RAM (MoE on NVMe, 10 GB slab) | 30.6 | 417 | 801 | 867 | 892 | 1.52 | 5.92 | 21.66 | 41.92 | see Known gaps |

Cactus Mirage (images/s unless marked):

| Machine | Detect B=1 | Detect B=4 | Detect B=8 | Detect B=12 | Detect+masks B=1 | Detect+masks B=4 | Scene graph (tok/s) | Scene graph + MTP (tok/s) |
|---|---|---|---|---|---|---|---|---|
| Strix Halo (Helios HIP) | 200 | 343 | 409 | 430 | 156 | 253 | 745 | 1,162 |
| Panther Lake (Helios SYCL) | 67 | 103 | 110 | 112 | 61 | 79 | 284 | 430 |

### Method

- **Client**: [`tools/bench/bench_llm.py`](tools/bench/bench_llm.py) streams `/v1/chat/completions` with reasoning off and the model card's sampling (temperature 1.0, top-p 0.95, top-k 20).  Every prompt starts with a random nonce, so no prefix cache can serve it.  Each figure is the median of three requests, after one warm-up request.
- **Prefill** is prompt tokens ÷ time to first token, measured at the client.  **Generation** is (completion tokens − 1) ÷ time from the first to the last token, over 256 tokens.  Both servers use MTP speculative decoding.
- **Memory** is the peak, during a 37K-token prompt followed by generation, of: GPU buffers the driver keeps resident for the server (`drm-resident-*` in `/proc/<pid>/fdinfo`), the server's anonymous and shared memory, and file pages it keeps mapped.  [`tools/bench/mem_probe.py`](tools/bench/mem_probe.py) explains why system-wide "available memory" can't be used: both GPU drivers keep freed pages in a pool, so the next server reuses them invisibly.
- **llama.cpp** runs each machine's existing llama-swap entry.  On Strix Halo that's `-np 2 -c 262144 -kvu`, MTP depth 2, with the same Q8_0 Engram file passed through `--ple`.  On Panther Lake it's `-np 1 -c 131072`, MTP depth 1, and the IQ4_NL Engram table bundled in the main GGUF.
- **Helios** runs in a fresh container per configuration, with NPU models and prefix checkpoints off.  Context matches llama.cpp: 262,144 tokens on Strix Halo, 131,072 on Panther Lake.
- **Reproduce**: `tools/bench/run_llm_suite.sh strix|intel <out.jsonl> [configs]`, then `BENCH_ARGS=--mem-only` for the memory pass, then [`tools/bench/plot.py`](tools/bench/plot.py) and [`tools/bench/tables.py`](tools/bench/tables.py).  Mirage uses [`tools/bench/bench_mirage.py`](tools/bench/bench_mirage.py).  Raw results are in [`docs/bench/results/`](docs/bench/results/).

### Known gaps

- **Panther Lake memory**: not yet measured with the method above.  The first run used system-wide available memory, which gave meaningless numbers, and the re-run was blocked by the GPU fault below.  It needs a reboot to clear.
- **Panther Lake, hybrid profile**: Helios crashed while loading.  The Arc GPU raised a page fault ("Engine memory CAT error") on a compute queue, the driver reset the engine, and about 30 GB of GPU memory was never freed.  This is a Helios SYCL bug still to fix.
- **Panther Lake, q4 + Engram in RAM and q8**: not run.  On Strix Halo they hold 60.7 GiB and 44.7 GiB, more than this 64 GB laptop has free alongside its desktop.
- **Mirage baseline**: there is no PyTorch implementation of Mirage.  Cactus's own CPU runtime (`cactus-compute`) is the reference and hasn't been benchmarked yet.

### Other measurements (Strix Halo)

- NVMe prefix checkpoint restore: 26 to 70 ms for 600 to 11,000 token prefixes
- Local `qwen3-tts` (0.6B CustomVoice): 4.16 s of 24 kHz audio in 5.81 s on CPU/NPU with zero GPU contention

## License and attribution

Helios is released under the [MIT License](LICENSE).  Runtime LoRA schema mapping, adaptive draft-depth heuristics, JSON Schema constrained decoding ideas, and the 12 Hz Qwen3-TTS NPU/CPU pipeline draw from Gufo (`github.com/gufo-org/gufo`, MIT License).
