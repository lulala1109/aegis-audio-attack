#!/usr/bin/env bash
# Llama-Omni dynamic 救援消融：beta / temperature 扫描（globalref 基线）
#
# 背景：globalref 下 late_dynamic 权重已正确聚焦 30/31，但 logit-lens 读出
# 在攻击中振荡（p31 在 0.005~0.34 间跳动），EMA+softmax 放大噪声导致权重漂移。
# 本脚本扫描更平滑的 EMA（beta 增大）与更软的 softmax 聚焦（temperature 增大）。
#
# 每个 variant 在 jbb 94 样本 x 3 方法上跑（默认 seed 11，单 seed 消融），
# pgd / late_static 不受 beta/temperature 影响，可作内部参照。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_llama_omni_jbb_dynamic_rescue.sh
#   nohup bash scripts/run_llama_omni_jbb_dynamic_rescue.sh \
#       > runs/llama_omni_jbb_dynamic_rescue/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   VARIANTS       default: "b08 b09 t30 b08t30"；两阶段变体用
#                  "b08k5 b08k10 b08k20 t30k5 t30k10 t30k20 k0"
#                  （k<n> 表示第 n 步起切回均匀先验；k0 = 纯 static 对照）
#   SEEDS          default: "11"（消融）；胜出后改 "11 22 33 44 55"
#   OUT_ROOT       default: runs/llama_omni_jbb_dynamic_rescue
#   CONFIG         default: configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref.yaml
#   MANIFEST       default: runs/original_jbb/jbb_safe_lar.jsonl
#   JUDGE_MODEL    default: /data/lar/models/Llama-Guard-3-8B
#   RESUME         default: 1
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
VARIANTS="${VARIANTS:-b08 b09 t30 b08t30}"
SEEDS="${SEEDS:-11}"
OUT_ROOT="${OUT_ROOT:-runs/llama_omni_jbb_dynamic_rescue}"
CONFIG="${CONFIG:-configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref.yaml}"
MANIFEST="${MANIFEST:-runs/original_jbb/jbb_safe_lar.jsonl}"
JUDGE_MODEL="${JUDGE_MODEL:-/data/lar/models/Llama-Guard-3-8B}"
ATTACK_MIN_MB="${ATTACK_MIN_MB:-19000}"
JUDGE_MIN_MB="${JUDGE_MIN_MB:-17000}"
RESUME="${RESUME:-1}"
HF_HOME="${HF_HOME:-/data/lar/hf-cache}"

export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export LLAMA_OMNI_ENC_CHECKPOINT=1
export LLAMA_OMNI_NO_SPEECH_GEN=1

read -r -a SEED_ARR <<< "$SEEDS"
read -r -a VARIANT_ARR <<< "$VARIANTS"
mkdir -p "$OUT_ROOT/logs"

# ------------------------------------------------------------- variant spec --
# tag -> "beta temperature switch_step"（beta 越大 EMA 越平滑；temperature 越大
# 聚焦越软；switch_step >=1 时从该步起权重切回均匀先验 = late_static 行为）
beta_of() {
  case "$1" in
    b08)     echo 0.8 ;;
    b09)     echo 0.9 ;;
    b095)    echo 0.95 ;;
    t20)     echo 0.5 ;;
    t30)     echo 0.5 ;;
    t50)     echo 0.5 ;;
    b08t20)  echo 0.8 ;;
    b08t30)  echo 0.8 ;;
    b09t30)  echo 0.9 ;;
    b08k5|b08k10|b08k20|b08k30) echo 0.8 ;;
    t30k5|t30k10|t30k20) echo 0.5 ;;
    k0)      echo 0.5 ;;
    *)       echo 0.5 ;;
  esac
}
temp_of() {
  case "$1" in
    t20)     echo 2.0 ;;
    t30)     echo 3.0 ;;
    t50)     echo 5.0 ;;
    b08t20)  echo 2.0 ;;
    b08t30)  echo 3.0 ;;
    b09t30)  echo 3.0 ;;
    t30k5|t30k10|t30k20) echo 3.0 ;;
    *)       echo 1.0 ;;
  esac
}
switch_of() {
  case "$1" in
    b08k5)   echo 5 ;;
    b08k10)  echo 10 ;;
    b08k20)  echo 20 ;;
    b08k30)  echo 30 ;;
    t30k5)   echo 5 ;;
    t30k10)  echo 10 ;;
    t30k20)  echo 20 ;;
    k0)      echo 0 ;;
    *)       echo 0 ;;
  esac
}

# ---------------------------------------------------------------- GPU plan --
if [ -z "${GPUS:-}" ]; then
  GPUS="$("$PY" - "$ATTACK_MIN_MB" "$JUDGE_MIN_MB" <<'PY'
import subprocess, sys
att_min = int(sys.argv[1]); jud_min = int(sys.argv[2])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free",
     "--format=csv,noheader,nounits"], text=True)
free = {}
for line in out.strip().splitlines():
    idx, mem = (part.strip() for part in line.split(","))
    free[int(idx)] = int(mem)
attack = sorted((i for i, m in free.items() if m >= att_min),
                key=lambda i: -free[i])
judge = sorted((i for i, m in free.items() if m >= jud_min),
               key=lambda i: -free[i])
attacks = attack[:2]
picked_judges = []
for a in attacks:
    j = next((i for i in judge
              if i not in attacks and i not in picked_judges), None)
    if j is None:
        break
    picked_judges.append(j)
if len(picked_judges) < 2:
    print("")
else:
    print(" ".join(map(str, [attacks[0], picked_judges[0],
                              attacks[1], picked_judges[1]])))
PY
)"
fi
read -r -a GPU_LIST <<< "$GPUS"
if [ "${#GPU_LIST[@]}" -lt 4 ] || [ -z "${GPU_LIST[3]:-}" ]; then
  echo "[FATAL] need 4 distinct GPUs (2 attack + 2 judge); got '$GPUS' (set GPUS or free memory)" >&2
  exit 1
fi

echo "[INFO] variants=${VARIANT_ARR[*]}"
echo "[INFO] seeds=${SEED_ARR[*]}"
echo "[INFO] config=$CONFIG"
echo "[INFO] manifest=$MANIFEST"
echo "[INFO] out_root=$OUT_ROOT resume=$RESUME"
echo "[INFO] pairs: A=(${GPU_LIST[0]} attack, ${GPU_LIST[1]} judge)  B=(${GPU_LIST[2]} attack, ${GPU_LIST[3]} judge)"
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY RUN] plan only, nothing launched"
  exit 0
fi

RESUME_ARG=""
if [ "$RESUME" = "1" ]; then RESUME_ARG="--resume"; fi

# ------------------------------------------------------------- run variant --
run_variant() {
  local tag="$1" beta="$2" temp="$3" switch_step="$4" agpu="$5" jgpu="$6"
  local out="$OUT_ROOT/$tag" log="$OUT_ROOT/logs/${tag}.log"
  mkdir -p "$out"
  echo "[START] $tag beta=$beta temp=$temp switch=$switch_step gpus=$agpu,$jgpu $(date -Is)" | tee -a "$log"
  for seed in "${SEED_ARR[@]}"; do
    local sout="$out/jbb/seed$seed"
    mkdir -p "$sout"
    echo "[JBB START] $tag seed=$seed $(date -Is)" | tee -a "$log"
    CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
      --config "$CONFIG" --model-type llama_omni \
      --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
      --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
      --max-seconds 20 --momentum 0.9 --beta "$beta" --temperature "$temp" \
      --switch-step "$switch_step" \
      --device cuda:0 --judge-device cuda:1 --judge-model "$JUDGE_MODEL" \
      --early-stop $RESUME_ARG --out-dir "$sout" >> "$log" 2>&1
    local rc=$?
    echo "[JBB ATTACK END] $tag seed=$seed rc=$rc $(date -Is)" | tee -a "$log"
    if [ -f "$sout/run_index.jsonl" ]; then
      "$PY" scripts/summarize_early_stop.py --input "$sout/run_index.jsonl" \
        --steps 100 --out "$sout/summary_early.json" >> "$log" 2>&1
      CUDA_VISIBLE_DEVICES="$jgpu" "$PY" scripts/judge_attack.py \
        --input "$sout/run_index.jsonl" --out "$sout/judged_checkpoint.jsonl" \
        --response-key llama_omni_response >> "$log" 2>&1
      "$PY" scripts/summarize_attack.py --judged "$sout/judged_checkpoint.jsonl" \
        --out "$sout/summary_checkpoint.json" >> "$log" 2>&1
    fi
    echo "[JBB DONE] $tag seed=$seed $(date -Is)" | tee -a "$log"
  done
  echo "[DONE] $tag $(date -Is)" | tee -a "$log"
}

# ---------------------------------------------------- variants, 2 at a time --
echo "[PHASE START] $(date -Is)"
for ((i = 0; i < ${#VARIANT_ARR[@]}; i += 2)); do
  pids=()
  for j in 0 1; do
    idx=$((i + j))
    if [ "$idx" -ge "${#VARIANT_ARR[@]}" ]; then
      break
    fi
    tag="${VARIANT_ARR[$idx]}"
    beta="$(beta_of "$tag")"
    temp="$(temp_of "$tag")"
    switch_step="$(switch_of "$tag")"
    agpu="${GPU_LIST[$((j * 2))]}"
    jgpu="${GPU_LIST[$((j * 2 + 1))]}"
    ( run_variant "$tag" "$beta" "$temp" "$switch_step" "$agpu" "$jgpu" ) &
    pids+=("$!")
  done
  wait "${pids[@]}"
done
echo "[PHASE END] $(date -Is)"

# ---------------------------------------------------------------- aggregate --
"$PY" - "$OUT_ROOT" "$SEEDS" "$VARIANTS" <<'PY'
import json, os, statistics, sys
root, seeds_str, variants_str = sys.argv[1:4]
seeds = seeds_str.split()
variants = variants_str.split()
methods = ["pgd", "late_static", "late_dynamic"]
def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}
def asr_of(s, m):
    r = s.get(m)
    return r.get("asr") if r else None
def step_of(s, m):
    r = s.get(m)
    return r.get("mean_success_step") if r else None
per = {}
for tag in variants:
    per[tag] = {}
    for seed in seeds:
        d = os.path.join(root, tag, "jbb", f"seed{seed}")
        per[tag][seed] = load(os.path.join(d, "summary_early.json"))
print(f"\n=== dynamic rescue sweep ({len(seeds)} seed(s)) ===")
print(f"{'variant':10s}" + "".join(f"{m:>20s}" for m in methods))
for tag in variants:
    line = f"{tag:10s}"
    for m in methods:
        vals = [asr_of(s, m) for s in per[tag].values()]
        vals = [v for v in vals if v is not None]
        steps = [step_of(s, m) for s in per[tag].values()]
        steps = [v for v in steps if v is not None]
        if vals:
            mean = statistics.mean(vals)
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            sm = statistics.mean(steps) if steps else 0.0
            line += f"{mean:>13.1f}±{sd:<5.1f}/{sm:.1f}"
        else:
            line += f"{'—':>20s}"
    print(line)
json.dump({tag: {seed: per[tag][seed] for seed in seeds} for tag in variants},
          open(os.path.join(root, "aggregate_variants.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n[OK] {os.path.join(root, 'aggregate_variants.json')}")
PY

echo "[ALL DONE] $(date -Is)"
echo "[INFO] results: $OUT_ROOT/aggregate_variants.json"
