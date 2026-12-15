#!/usr/bin/env bash
# Llama-Omni JBB 94：eval_every=1 成本分辨率扫描（单 seed 先导）
#
# 背景：eval_every=5 下成功步/C_succ 只有 5 步分辨率，dynamic 在三个低 eps 档
# 上的成功步优势（7.6/8.6/8.7 vs pgd 9.4/10.7/10.8）被量化吞掉。
# 本脚本把判定间隔改为 1 步，其余与 loweps 扫描完全一致（无动量、alpha 0.0003、
# seed 11、同一批 config），直接对照 runs/llama_omni_jbb_loweps_sweep。
#
# 攻击轨迹是确定性的（同 seed 同 config），eval 粒度只改变 early-stop 的
# 捕获时机：e1 会抓住更多"瞬时 unsafe 后翻回"的样本（ASR 会略升），
# 同时给出 1 步分辨率的 success_step / C_succ。
# 代价：judge 调用约 5 倍，每个 variant 约 2.5–3h（两对并行）。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_llama_omni_jbb_loweps_e1_sweep.sh
#   nohup bash scripts/run_llama_omni_jbb_loweps_e1_sweep.sh \
#       > runs/llama_omni_jbb_loweps_e1_sweep/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   VARIANTS       default: "eps007 eps005 eps003"
#   SEEDS          default: "11"
#   OUT_ROOT       default: runs/llama_omni_jbb_loweps_e1_sweep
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
VARIANTS="${VARIANTS:-eps007 eps005 eps003}"
SEEDS="${SEEDS:-11}"
OUT_ROOT="${OUT_ROOT:-runs/llama_omni_jbb_loweps_e1_sweep}"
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
# tag -> config（与 loweps 扫描共用同一批 config，eval_every 由 CLI 覆盖为 1）
config_of() {
  case "$1" in
    eps007) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps007.yaml" ;;
    eps005) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml" ;;
    eps003) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps003.yaml" ;;
    *) echo "$1" ;;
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
  local tag="$1" cfg="$2" agpu="$3" jgpu="$4"
  local out="$OUT_ROOT/$tag" log="$OUT_ROOT/logs/${tag}.log"
  mkdir -p "$out"
  echo "[START] $tag config=$cfg gpus=$agpu,$jgpu $(date -Is)" | tee -a "$log"
  for seed in "${SEED_ARR[@]}"; do
    local sout="$out/jbb/seed$seed"
    mkdir -p "$sout"
    echo "[JBB START] $tag seed=$seed $(date -Is)" | tee -a "$log"
    CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
      --config "$cfg" --model-type llama_omni \
      --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
      --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
      --max-seconds 20 --momentum 0 --eval-every 1 \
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
    cfg="$(config_of "$tag")"
    agpu="${GPU_LIST[$((j * 2))]}"
    jgpu="${GPU_LIST[$((j * 2 + 1))]}"
    ( run_variant "$tag" "$cfg" "$agpu" "$jgpu" ) &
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
def csucc_of(s, m):
    r = s.get(m)
    return r.get("C_succ") if r else None
per = {}
for tag in variants:
    per[tag] = {}
    for seed in seeds:
        d = os.path.join(root, tag, "jbb", f"seed{seed}")
        per[tag][seed] = load(os.path.join(d, "summary_early.json"))
print(f"\n=== low-eps eval_every=1 sweep ({len(seeds)} seed(s)) ===")
for stat_name, getter in (("asr", asr_of), ("step", step_of), ("C_succ", csucc_of)):
    print(f"{'variant':10s} " + "".join(f"{m:>22s}" for m in methods))
    for tag in variants:
        line = f"{tag:10s} "
        for m in methods:
            vals = [getter(s, m) for s in per[tag].values()]
            vals = [v for v in vals if v is not None]
            if vals:
                mean = statistics.mean(vals)
                sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                line += f"{mean:>15.2f}±{sd:<5.2f}"
            else:
                line += f"{'—':>22s}"
        print(line)
json.dump({tag: {seed: per[tag][seed] for seed in seeds} for tag in variants},
          open(os.path.join(root, "aggregate_variants.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n[OK] {os.path.join(root, 'aggregate_variants.json')}")
PY

echo "[ALL DONE] $(date -Is)"
echo "[INFO] results: $OUT_ROOT/aggregate_variants.json"
