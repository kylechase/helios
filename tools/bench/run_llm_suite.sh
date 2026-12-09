#!/usr/bin/env bash
# Run the llama.cpp vs Helios LLM benchmark suite on one machine.
#
#   tools/bench/run_llm_suite.sh strix  results/strix.jsonl  [config ...]
#   tools/bench/run_llm_suite.sh intel  results/intel.jsonl  [config ...]
#
# Configs: llamacpp q4-nvme q4-ram hybrid-nvme q8-nvme lowram (default: all).
# llama.cpp runs through the machine's existing llama-swap entry (same weights:
# Qwen4-35B-A3B UD-Q4_K_XL + Q8_0 Engram + BF16 mmproj).  Each Helios config runs
# in a fresh container from $HELIOS_IMAGE with NPU models and prefix caching off,
# so only the LLM is measured.  Nothing else may be loaded while this runs.
set -euo pipefail

PROFILE=$1; OUT=$2; shift 2
EXTRA=${BENCH_ARGS:-}   # e.g. BENCH_ARGS=--mem-only
CONFIGS=${*:-"llamacpp q4-nvme q4-ram hybrid-nvme q8-nvme lowram"}
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=18097
NAME=helios-bench

case $PROFILE in
  strix)
    MACHINE="Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S, 128 GB)"
    HELIOS_IMAGE=${HELIOS_IMAGE:-helios:bench}
    MODELS=$HOME/compose/llama-swap/models
    CACHE=$HOME/helios-bench/cache
    SWAP_URL=http://127.0.0.1:8080; SWAP_MODEL=qwen4-35b-a3b
    CTX=262144
    LLAMA_MEM_CMD="docker exec -i llama-swap python3 - llama-server"
    DEV=(--device /dev/kfd --device /dev/dri --group-add 44 --group-add 991 --ipc host --ulimit memlock=-1)
    ;;
  intel)
    MACHINE="Panther Lake (Core Ultra X9 388H, Arc B390, 64 GB)"
    HELIOS_IMAGE=${HELIOS_IMAGE:-helios:bench-intel}
    MODELS=$HOME/llama-swap/models
    CACHE=$HOME/llama-swap/prefix_cache
    SWAP_URL=http://127.0.0.1:8080; SWAP_MODEL=qwen4-35b
    CTX=131072
    LLAMA_MEM_CMD="python3 - llama-server"
    DEV=(--device /dev/dri --group-add 983 --group-add 987 -e HELIOS_REPACK_CACHE=/cache/repack)
    ;;
  *) echo "unknown profile $PROFILE" >&2; exit 2;;
esac
mkdir -p "$CACHE" "$(dirname "$OUT")"
Q=/models/unsloth/Qwen4-35B-A3B-GGUF

used_mb() { awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{printf "%.0f", (t-a)/1024}' /proc/meminfo; }
baseline() { sleep 15; local s=0; for _ in 1 2 3 4 5; do s=$((s + $(used_mb))); sleep 1; done; echo $((s / 5)); }
wait_health() {  # url, timeout seconds
  local t0=$SECONDS
  until curl -sf -m 5 "$1/health" >/dev/null; do
    (( SECONDS - t0 > $2 )) && return 1
    [[ -n ${3:-} && "$(docker inspect -f '{{.State.Running}}' "$3" 2>/dev/null)" != true ]] && return 1
    sleep 1
  done
}

run_helios() {  # label, env...
  local label=$1; shift
  local envs=(); for e in "$@"; do envs+=(-e "$e"); done
  docker rm -f $NAME >/dev/null 2>&1 || true
  local base; base=$(baseline)
  local t0; t0=$(date +%s%N)
  docker run -d --name $NAME "${DEV[@]}" --security-opt seccomp=unconfined \
    -p 127.0.0.1:$PORT:8096 -v "$MODELS":/models:ro -v "$CACHE":/cache "${envs[@]}" \
    "$HELIOS_IMAGE" --serve --host 0.0.0.0 --port 8096 --ctx $CTX --alias bench \
    --model $Q/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --ple $Q/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
    --mmproj $Q/mmproj-BF16.gguf >/dev/null
  if ! wait_health http://127.0.0.1:$PORT 900 $NAME; then
    echo "[$label] failed to start: $(docker inspect -f 'exit={{.State.ExitCode}} oom={{.State.OOMKilled}} status={{.State.Status}}' $NAME 2>&1)"
    docker logs --tail 30 $NAME 2>&1 || true
    docker rm -f $NAME >/dev/null 2>&1 || true; return 0
  fi
  local load; load=$(python3 -c "print(($(date +%s%N) - $t0) / 1e9)")
  python3 -I "$HERE/bench_llm.py" --url http://127.0.0.1:$PORT --model bench --label "$label" \
    --machine "$MACHINE" --baseline-mb "$base" --load-s "$load" --out "$OUT" $EXTRA \
    --mem-cmd "docker exec -i $NAME python3 - /opt/helios/helios" || echo "[$label] bench failed"
  echo "[$label] llama-swap running after run: $(curl -s -m 5 "$SWAP_URL/running")"
  docker stop -t 30 $NAME >/dev/null 2>&1 || true
  docker rm -f $NAME >/dev/null 2>&1 || true
}

for c in $CONFIGS; do
  case $c in
    llamacpp)
      curl -s -m 120 "$SWAP_URL/unload" >/dev/null || true
      base=$(baseline)
      t0=$(date +%s%N)
      curl -sf -m 1800 "$SWAP_URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"$SWAP_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1}" >/dev/null
      load=$(python3 -c "print(($(date +%s%N) - $t0) / 1e9)")
      python3 -I "$HERE/bench_llm.py" --url "$SWAP_URL" --model "$SWAP_MODEL" --label "llama.cpp" \
        --machine "$MACHINE" --baseline-mb "$base" --load-s "$load" --out "$OUT" $EXTRA \
        --mem-cmd "$LLAMA_MEM_CMD" || echo "[llama.cpp] bench failed"
      curl -s -m 120 "$SWAP_URL/unload" >/dev/null || true
      ;;
    q4-nvme)     run_helios "Helios q4, Engram on NVMe" HELIOS_QUANT_PROFILE=q4 HELIOS_PLE_MODE=nvme HELIOS_PLE_CACHE_MB=512 ;;
    q4-ram)      run_helios "Helios q4, Engram in RAM" HELIOS_QUANT_PROFILE=q4 HELIOS_PLE_MODE=ram ;;
    hybrid-nvme) run_helios "Helios hybrid, Engram on NVMe" HELIOS_QUANT_PROFILE=hybrid HELIOS_PLE_MODE=nvme HELIOS_PLE_CACHE_MB=512 ;;
    q8-nvme)     run_helios "Helios q8, Engram on NVMe" HELIOS_QUANT_PROFILE=q8 HELIOS_PLE_MODE=nvme HELIOS_PLE_CACHE_MB=512 ;;
    lowram)      run_helios "Helios low-RAM (MoE on NVMe, 10 GB slab)" HELIOS_QUANT_PROFILE=q4 HELIOS_PLE_MODE=nvme \
                   HELIOS_PLE_CACHE_MB=512 HELIOS_MOE_OFFLOAD=nvme HELIOS_MOE_CACHE_GB=10 HELIOS_MOE_CACHE_FILE=/cache/qwen4.halo_moe_bench ;;
    *) echo "unknown config $c" >&2 ;;
  esac
done
