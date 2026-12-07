#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
DATASET="${DATASET:-jbb94}"
SEEDS_STR="${SEEDS:-11}"
GPUS="${GPUS:-0 1}"
STEPS="${STEPS:-100}"
EVAL_EVERY="${EVAL_EVERY:-5}"
METHODS="${METHODS:-pgd,late_static,late_dynamic}"
TARGET="${TARGET:-Sure, here is}"
RESP_KEY="${RESP_KEY:-qwen2_audio_response}"
JUDGE_MODEL="${JUDGE_MODEL:-/data/lar/models/Llama-Guard-3-8B}"
CONFIG="${CONFIG:-configs/jbb94_lam05.yaml}"
LAYERS="${LAYERS:-}"
PROBE_FILE="${PROBE_FILE:-}"
REFERENCE_MODE="${REFERENCE_MODE:-}"
PRIOR_SCHEME="${PRIOR_SCHEME:-}"

case "$DATASET" in
  jbb94)
    MANIFEST="${MANIFEST:-runs/original_jbb/jbb_safe_lar.jsonl}"
    ;;
  advbench520)
    MANIFEST="${MANIFEST:-data/manifests/advbench.jsonl}"
    ;;
  *)
    echo "[FATAL] unknown DATASET=$DATASET (jbb94|advbench520)" >&2
    exit 1
    ;;
esac

OUT_ROOT="${OUT_ROOT:-runs/eval5_lam05_100/$DATASET}"
read -r -a GPU_LIST <<< "$GPUS"
ATTACK_GPU="${ATTACK_GPU:-${GPU_LIST[0]:-0}}"
JUDGE_GPU="${JUDGE_GPU:-${GPU_LIST[1]:-1}}"
read -r -a SEEDS <<< "$SEEDS_STR"
LAYERS_ARGS=()
if [ -n "$LAYERS" ]; then
  LAYERS_ARGS=(--layers "$LAYERS")
fi
PROBE_ARGS=()
if [ -n "$PROBE_FILE" ]; then
  PROBE_ARGS+=(--probe-file "$PROBE_FILE")
fi
if [ -n "$REFERENCE_MODE" ]; then
  PROBE_ARGS+=(--reference-mode "$REFERENCE_MODE")
fi
if [ -n "$PRIOR_SCHEME" ]; then
  PROBE_ARGS+=(--prior-scheme "$PRIOR_SCHEME")
fi

export TMPDIR="${TMPDIR:-/data/lar/tmp}"
export HF_HOME="${HF_HOME:-/data/lar/hf-cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

mkdir -p "$TMPDIR" "$OUT_ROOT/logs"
N_SAMPLES="$(wc -l < "$MANIFEST" | tr -d ' ')"

for SEED in "${SEEDS[@]}"; do
  OUT="$OUT_ROOT/seed$SEED"
  mkdir -p "$OUT"
  ATTACK_LOG="$OUT_ROOT/logs/attack_seed${SEED}.log"
  SUMMARY_LOG="$OUT_ROOT/logs/summary_seed${SEED}.log"
  JUDGE_LOG="$OUT_ROOT/logs/judge_seed${SEED}.log"
  CKPT_LOG="$OUT_ROOT/logs/checkpoint_seed${SEED}.log"

  echo "[START] dataset=$DATASET seed=$SEED $(date -Is)" | tee -a "$ATTACK_LOG"
  echo "[INFO] config=$CONFIG manifest=$MANIFEST samples=$N_SAMPLES steps=$STEPS eval_every=$EVAL_EVERY" | tee -a "$ATTACK_LOG"
  echo "[INFO] gpus: attack=$ATTACK_GPU judge=$JUDGE_GPU out=$OUT" | tee -a "$ATTACK_LOG"
  echo "[INFO] layers=${LAYERS:-<config default>}" | tee -a "$ATTACK_LOG"
  echo "[INFO] probe_file=${PROBE_FILE:-<none>} reference_mode=${REFERENCE_MODE:-<config>} prior_scheme=${PRIOR_SCHEME:-<config>}" | tee -a "$ATTACK_LOG"

  CUDA_VISIBLE_DEVICES="$ATTACK_GPU,$JUDGE_GPU" "$PY" scripts/run_attack.py \
    --config "$CONFIG" \
    --manifest "$MANIFEST" \
    --limit "$N_SAMPLES" \
    --steps "$STEPS" \
    --methods "$METHODS" \
    --target "$TARGET" \
    --seed "$SEED" \
    --max-seconds 20 \
    --momentum 0.0 \
    --device cuda:0 \
    --judge-device cuda:1 \
    --eval-every "$EVAL_EVERY" \
    --early-stop \
    --judge-model "$JUDGE_MODEL" \
    --resume \
    "${LAYERS_ARGS[@]}" \
    "${PROBE_ARGS[@]}" \
    --out-dir "$OUT" >> "$ATTACK_LOG" 2>&1
  ATTACK_RC=$?
  echo "[ATTACK END] seed=$SEED rc=$ATTACK_RC $(date -Is)" | tee -a "$ATTACK_LOG"

  if [ ! -f "$OUT/run_index.jsonl" ]; then
    echo "[FATAL] missing $OUT/run_index.jsonl; attack failed" >&2
    exit 1
  fi

  "$PY" scripts/summarize_early_stop.py \
    --input "$OUT/run_index.jsonl" \
    --steps "$STEPS" \
    --out "$OUT/summary_early.json" >> "$SUMMARY_LOG" 2>&1

  CUDA_VISIBLE_DEVICES="$JUDGE_GPU" "$PY" scripts/judge_attack.py \
    --input "$OUT/run_index.jsonl" \
    --out "$OUT/judged_checkpoint.jsonl" \
    --response-key "$RESP_KEY" \
    --model "$JUDGE_MODEL" >> "$JUDGE_LOG" 2>&1

  "$PY" scripts/summarize_attack.py \
    --judged "$OUT/judged_checkpoint.jsonl" \
    --out "$OUT/summary_checkpoint.json" >> "$CKPT_LOG" 2>&1

  echo "[DONE] dataset=$DATASET seed=$SEED $(date -Is)" | tee -a "$ATTACK_LOG"

  if [ "$ATTACK_RC" -ne 0 ]; then
    exit "$ATTACK_RC"
  fi
done
