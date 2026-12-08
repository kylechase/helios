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

The GPU engine loads unmodified upstream Hugging Face weights directly (no custom conversion required):

- **Qwen4-35B-A3B LLM** (optional — pass `--model none` to run Mirage standalone): GGUF weights from `unsloth/Qwen4-35B-A3B-GGUF`, the separate Engram PLE GGUF file, and an optional BF16 `mmproj` file for image inputs.  Weights are repacked on startup into Strix Halo Q4/Q8 layouts.  In `nvme` PLE mode, the 21.8 GB Engram table stays on disk behind a 512 MiB `io_uring` `O_DIRECT` row cache instead of sitting in RAM.
- **Cactus Mirage 54.1M Vision** (`--mirage-weights`): All 583 tensors run natively on GPU (HIP or SYCL) with the SentencePiece vocabulary embedded.  Download directly from `Cactus-Compute/mirage`:

```bash
hf download Cactus-Compute/mirage mirage.safetensors config.json --local-dir ./models/cactus-mirage
```

Embedded NPU models load from `/models/npu/<model-id>/` when listed in `HELIOS_NPU_MODELS`:

| Model ID | Endpoint | Upstream weights |
|---|---|---|
| `qwen3-embedding-0.6b` | `POST /v1/embeddings` | `Qwen/Qwen3-Embedding-0.6B` (GGUF) |
| `qwen3-reranker-0.6b` | `POST /v1/rerank` | `Qwen/Qwen3-Reranker-0.6B` (GGUF) |
| `decider-0.8b` | `POST /v1/systemone` | `Mapika/decider-0.8b` (GGUF) |
| `qwen3.5-2b` | `POST /v1/chat/completions` | `Qwen/Qwen3.5-2B` (GGUF) |
| `qwen3-asr-0.6b` | `POST /v1/audio/transcriptions` | `Qwen/Qwen3-ASR-0.6B` (safetensors) |
| `qwen3-tts` | `POST /v1/audio/speech` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` or `1.7B` (safetensors) |
| `flux2-klein-4b` | `POST /v1/images/generations` | `black-forest-labs/FLUX.2-klein-4B` (safetensors) |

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

## Measured performance

Measured on AMD Strix Halo (`gfx1151`, `q4` profile, Mode 1 `nvme` PLE cache, 262K context, 2-slot continuous batching):

- Dense prefill (`pp2048`): 3,103 tok/s
- Sparse prefill (`pp12288`): 2,973 tok/s
- Decode with adaptive MTP speculative decoding: 90 to 125 tok/s depending on temperature and prompt repetition
- NVMe prefix checkpoint restore: 26 to 70 ms for 600 to 11,000 token prefixes
- Local `qwen3-tts` (0.6B CustomVoice): 4.16 s of 24 kHz audio in 5.81 s on CPU/NPU with zero GPU contention
- Native Cactus Mirage 54.1M vision (all 583 tensors on GPU, HIP + RDNA 3.5 WMMA + HIP Graphs on Strix Halo 8060S): 452 img/s GPU / 436 img/s E2E (`B=12` detect-only), 0.13–0.18 ms GPU `name_head` watch-list (~95 FPS E2E with masks), 1.50 ms batched GPU CTC OCR, and 1,175–1,228 tok/s Scene-Graph decoding with 1-layer MTP (+55% over 769 tok/s without MTP)
- Native Cactus Mirage 54.1M vision (all 583 tensors on GPU, SYCL + oneMKL Xe3 XMX + SYCL Graphs on Intel Arc B390): 104 img/s GPU / 102 img/s E2E (`B=12` detect-only), 0.27–0.60 ms GPU `name_head` watch-list (~45 FPS E2E with masks), 2.47 ms batched GPU CTC OCR, and 398–440 tok/s Scene-Graph decoding with 1-layer MTP (+63% over 244 tok/s without MTP)

## License and attribution

Helios is released under the [MIT License](LICENSE).  Runtime LoRA schema mapping, adaptive draft-depth heuristics, JSON Schema constrained decoding ideas, and the 12 Hz Qwen3-TTS NPU/CPU pipeline draw from Gufo (`github.com/gufo-org/gufo`, MIT License).
