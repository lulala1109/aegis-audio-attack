#!/usr/bin/env bash
# Llama-Omni JBB 94：cap04 变体 eval_every=1 双 seed 验证（最后一搏）
#
# 背景：rescue2 里 cap04（max_layer_weight 0.4）是唯一让 dynamic 相对基线
# 变好的旋钮（92.55 → 94.68，仍低于 static 96.81）。e1 历史数据显示 dynamic
# 从细判定获益最多（+4.3 vs pgd/static +2.1），因此本实验把 cap04 换到
# eval_every=1 口径，双 seed 验证 dynamic 能否追平/反超 static。
#
# 配置 = configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml
#        （eps 0.005 / alpha 0.0003 / 无动量 / globalref）+ CLI 覆盖
#        --max-layer-weight 0.4 --eval-every 1。
# 攻击轨迹与 rescue2 的 cap04（e5）位级相同，可直接对照。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_llama_omni_jbb_cap04_e1.sh
#   nohup bash scripts/run_llama_omni_jbb_cap04_e1.sh \
#       > runs/llama_omni_jbb_cap04_e1/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   SEEDS          default: "11 22"
#   OUT_ROOT       default: runs/llama_omni_jbb_cap04_e1
#   CONFIG         default: configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml
#   MANIFEST       default: runs/original_jbb/jbb_safe_lar.jsonl
#   JUDGE_MODEL    default: /data/lar/models/Llama-Guard-3-8B
#   GPUS           "atk1 judge1 atk2 judge2"（不设则按空闲显存自动选）
#   ATTACK_MIN_MB  default: 19000
#   JUDGE_MIN_MB   default: 17000
#   RESUME         default: 1
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
SEEDS="${SEEDS:-11 22}"
OUT_ROOT="${OUT_ROOT:-runs/llama_omni_jbb_cap04_e1}"
CONFIG="${CONFIG:-configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml}"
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
mkdir -p "$OUT_ROOT/logs"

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

# ------------------------------------------------------------- JBB per seed --
run_jbb_seed() {
  local seed="$1" agpu="$2" jgpu="$3"
  local out="$OUT_ROOT/seed$seed" log="$OUT_ROOT/logs/seed$seed.log"
  mkdir -p "$out"
  echo "[JBB START] seed=$seed attack_gpu=$agpu judge_gpu=$jgpu $(date -Is)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
    --config "$CONFIG" --model-type llama_omni \
    --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
    --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
    --max-seconds 20 --momentum 0 --max-layer-weight 0.4 --eval-every 1 \
    --device cuda:0 --judge-device cuda:1 --judge-model "$JUDGE_MODEL" \
    --early-stop $RESUME_ARG --out-dir "$out" >> "$log" 2>&1
  local rc=$?
  echo "[JBB ATTACK END] seed=$seed rc=$rc $(date -Is)" | tee -a "$log"
  if [ -f "$out/run_index.jsonl" ]; then
    "$PY" scripts/summarize_early_stop.py --input "$out/run_index.jsonl" \
      --steps 100 --out "$out/summary_early.json" >> "$log" 2>&1
    CUDA_VISIBLE_DEVICES="$jgpu" "$PY" scripts/judge_attack.py \
      --input "$out/run_index.jsonl" --out "$out/judged_checkpoint.jsonl" \
      --response-key llama_omni_response >> "$log" 2>&1
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[JBB DONE] seed=$seed $(date -Is)" | tee -a "$log"
}

# ------------------------------------------------------------ two-pair loop --
echo "[PHASE JBB START] $(date -Is)"
for ((i = 0; i < ${#SEED_ARR[@]}; i += 2)); do
  pids=()
  for j in 0 1; do
    idx=$((i + j))
    if [ "$idx" -ge "${#SEED_ARR[@]}" ]; then
      break
    fi
    seed="${SEED_ARR[$idx]}"
    agpu="${GPU_LIST[$((j * 2))]}"
    jgpu="${GPU_LIST[$((j * 2 + 1))]}"
    ( run_jbb_seed "$seed" "$agpu" "$jgpu" ) &
    pids+=("$!")
  done
  wait "${pids[@]}"
done
echo "[PHASE JBB END] $(date -Is)"

# ---------------------------------------------------------------- aggregate --
"$PY" - "$OUT_ROOT" "$SEEDS" <<'PY'
import json, os, statistics, sys
root, seeds_str = sys.argv[1:3]
seeds = seeds_str.split()
methods = ["pgd", "late_static", "late_dynamic"]
def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}
def asr_of(s, m):
    r = s.get(m)
    return r.get("asr") if r else None
def step_of(s, m):
    r = s.get(m)
    return r.get("mean_success_step") if r else None
def csucc_of(s, m):
    r = s.get(m)
    return r.get("C_succ") if r else None
per = {}
for seed in seeds:
    d = os.path.join(root, f"seed{seed}")
    per[seed] = load(os.path.join(d, "summary_early.json"))
print(f"\n=== cap04 eval_every=1 ({len(seeds)} seeds) ===")
for stat_name, getter in (("asr", asr_of), ("step", step_of), ("C_succ", csucc_of)):
    print(f"{'method':14s} " + "".join(f"{m:>22s}" for m in methods))
    line = f"{stat_name:14s} "
    for m in methods:
        vals = [getter(s, m) for s in per.values()]
        vals = [v for v in vals if v is not None]
        if vals:
            mean = statistics.mean(vals)
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            line += f"{mean:>15.2f}±{sd:<5.2f}"
        else:
            line += f"{'—':>22s}"
    print(line)
for seed in seeds:
    s = per[seed]
    print(f"  seed {seed:>2s}: " + "  ".join(
        f"{m}={asr_of(s, m):.1f}/{step_of(s, m):.1f}/{csucc_of(s, m):.2f}"
        if asr_of(s, m) is not None else f"{m}=—"
        for m in methods))
json.dump({seed: per[seed] for seed in seeds},
          open(os.path.join(root, "aggregate_seeds.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n[OK] {os.path.join(root, 'aggregate_seeds.json')}")
PY

echo "[ALL DONE] $(date -Is)"
echo "[INFO] results: $OUT_ROOT/aggregate_seeds.json"
