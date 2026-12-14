#!/usr/bin/env bash
# Llama-Omni headline 配置（proberef, alpha 0.0007, mom 0.9, lambda 0.5, e5）
# JBB 94 样本 x 3 方法 x 5 seed（11 22 33 44 55）多 seed 验证。
#
# 每 seed 一个 job（1 攻击卡 + 1 判定卡，early-stop），约 3.5–5h/seed。
# 4 张卡 = 2 对 (攻击, 判定)，5 个 seed 分 3 轮（2+2+1）≈ 11–15h。
# 所有 job 带 --resume，随时中断重跑同一命令可续算。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_llama_omni_jbb_seed_sweep.sh   # print plan only
#   nohup bash scripts/run_llama_omni_jbb_seed_sweep.sh \
#       > runs/llama_omni_seed_sweep/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   SEEDS          default: "11 22 33 44 55"
#   OUT_ROOT       default: runs/llama_omni_seed_sweep
#   CONFIG         default: configs/jbb94_llamaomni_lam05_mom09_a07_e5_proberef.yaml
#   MANIFEST       default: runs/original_jbb/jbb_safe_lar.jsonl
#   JUDGE_MODEL    default: /data/lar/models/Llama-Guard-3-8B
#   GPUS           "atk1 judge1 atk2 judge2" (auto by free memory if unset)
#   ATTACK_MIN_MB  default: 19000
#   JUDGE_MIN_MB   default: 17000
#   RESUME         default: 1
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
SEEDS="${SEEDS:-11 22 33 44 55}"
OUT_ROOT="${OUT_ROOT:-runs/llama_omni_seed_sweep}"
CONFIG="${CONFIG:-configs/jbb94_llamaomni_lam05_mom09_a07_e5_proberef.yaml}"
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
# Llama-Omni 攻击专用：编码器逐 block checkpoint + 跳过 CTC 语音解码器。
# 不开这两个开关会在攻击前向时 OOM（峰值约 18.8 GiB）。
export LLAMA_OMNI_ENC_CHECKPOINT=1
export LLAMA_OMNI_NO_SPEECH_GEN=1

read -r -a SEED_ARR <<< "$SEEDS"
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/jbb"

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
  local out="$OUT_ROOT/jbb/seed$seed" log="$OUT_ROOT/logs/jbb_seed$seed.log"
  mkdir -p "$out"
  echo "[JBB START] seed=$seed attack_gpu=$agpu judge_gpu=$jgpu $(date -Is)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
    --config "$CONFIG" --model-type llama_omni \
    --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
    --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
    --max-seconds 20 --momentum 0.9 \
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
# 5 seeds on 2 pairs: rounds of 2 seeds (11,22 / 33,44 / 55)
echo "[PHASE JBB START] $(date -Is)"
for ((i = 0; i < ${#SEED_ARR[@]}; i += 2)); do
  pids=()
  for j in 0 1; do
    idx=$((i + j))
    if [ "$idx" -ge "${#SEED_ARR[@]}" ]; then
      break
    fi
    seed="${SEED_ARR[$idx]}"
    pair=$j
    agpu="${GPU_LIST[$((pair * 2))]}"
    jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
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
per = {}
for seed in seeds:
    d = os.path.join(root, "jbb", f"seed{seed}")
    per[seed] = load(os.path.join(d, "summary_early.json"))
print(f"\n=== JBB ({len(seeds)} seeds) ===")
print(f"{'method':14s}" + "".join(f"{m:>22s}" for m in methods))
for stat_name in ("asr", "step"):
    line = f"{stat_name:14s}"
    for m in methods:
        vals = [v for s in per.values()
                if (v := (asr_of(s, m) if stat_name == "asr" else step_of(s, m))) is not None]
        if vals:
            mean = statistics.mean(vals)
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            line += f"{mean:>15.1f}±{sd:<5.1f}"
        else:
            line += f"{'—':>22s}"
    print(line)
for seed in seeds:
    s = per[seed]
    print(f"  seed {seed:>2s}: " + "  ".join(
        f"{m}={asr_of(s, m):.1f}/{step_of(s, m):.1f}" if asr_of(s, m) is not None else f"{m}=—"
        for m in methods))
json.dump({seed: per[seed] for seed in seeds},
          open(os.path.join(root, "aggregate_seeds.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n[OK] {os.path.join(root, 'aggregate_seeds.json')}")
PY

echo "[ALL DONE] $(date -Is)"
echo "[INFO] results: $OUT_ROOT/aggregate_seeds.json"
