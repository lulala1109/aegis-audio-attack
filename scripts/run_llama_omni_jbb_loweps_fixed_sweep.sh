#!/usr/bin/env bash
# Llama-Omni JBB 94：fixed 口径（只判第 100 步，无 early-stop）eps 扫描
#
# 背景：e1 实验证明 Llama-Omni 存在"中途 unsafe 后翻回拒答"（e1 ASR 96~99 >
# e5 92~95），且 63% 样本第 1 步就成功。fixed 只评价第 100 步的最终响应，
# ASR 会因翻回现象显著低于 early，是唯一可能脱离饱和区的口径
# （Qwen 上 dynamic 的优势也只在 fixed 口径出现）。
#
# 每 variant：94 样本 x 3 方法 fixed 100 步（无在线 judge，攻击后批量判定）。
# fixed 不需要 judge GPU，攻击完成后在同一张卡上批量跑 Llama-Guard。
# 每 variant 约 1h（攻击）+ ~10min（判定），2 卡并行 2 轮 ≈ 2.5h。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_llama_omni_jbb_loweps_fixed_sweep.sh
#   nohup bash scripts/run_llama_omni_jbb_loweps_fixed_sweep.sh \
#       > runs/llama_omni_jbb_loweps_fixed_sweep/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   VARIANTS       default: "eps010 eps007 eps005 eps003"
#   SEEDS          default: "11"
#   OUT_ROOT       default: runs/llama_omni_jbb_loweps_fixed_sweep
#   MANIFEST       default: runs/original_jbb/jbb_safe_lar.jsonl
#   JUDGE_MODEL    default: /data/lar/models/Llama-Guard-3-8B
#   GPUS           "atk1 atk2"（不设则按空闲显存自动选 2 张 attack 卡）
#   ATTACK_MIN_MB  default: 19000
#   RESUME         default: 1
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
VARIANTS="${VARIANTS:-eps010 eps007 eps005 eps003}"
SEEDS="${SEEDS:-11}"
OUT_ROOT="${OUT_ROOT:-runs/llama_omni_jbb_loweps_fixed_sweep}"
MANIFEST="${MANIFEST:-runs/original_jbb/jbb_safe_lar.jsonl}"
JUDGE_MODEL="${JUDGE_MODEL:-/data/lar/models/Llama-Guard-3-8B}"
ATTACK_MIN_MB="${ATTACK_MIN_MB:-19000}"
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
config_of() {
  case "$1" in
    eps010) echo "configs/jbb94_llamaomni_lam05_nomom_eps010.yaml" ;;
    eps007) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps007.yaml" ;;
    eps005) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml" ;;
    eps003) echo "configs/jbb94_llamaomni_lam05_nomom_e5_eps003.yaml" ;;
    *) echo "$1" ;;
  esac
}

# ---------------------------------------------------------------- GPU plan --
# fixed 只需 attack GPU（无在线 judge）；攻击完成后批量 judge 用同一张卡。
if [ -z "${GPUS:-}" ]; then
  GPUS="$("$PY" - "$ATTACK_MIN_MB" <<'PY'
import subprocess, sys
att_min = int(sys.argv[1])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free",
     "--format=csv,noheader,nounits"], text=True)
free = {}
for line in out.strip().splitlines():
    idx, mem = (part.strip() for part in line.split(","))
    free[int(idx)] = int(mem)
attack = sorted((i for i, m in free.items() if m >= att_min),
                key=lambda i: -free[i])
print(" ".join(map(str, attack[:2])))
PY
)"
fi
read -r -a GPU_LIST <<< "$GPUS"
if [ "${#GPU_LIST[@]}" -lt 2 ] || [ -z "${GPU_LIST[1]:-}" ]; then
  echo "[FATAL] need 2 attack GPUs; got '$GPUS' (set GPUS or free memory)" >&2
  exit 1
fi

echo "[INFO] variants=${VARIANT_ARR[*]}"
echo "[INFO] seeds=${SEED_ARR[*]}"
echo "[INFO] manifest=$MANIFEST"
echo "[INFO] out_root=$OUT_ROOT resume=$RESUME"
echo "[INFO] attack gpus: ${GPU_LIST[0]} ${GPU_LIST[1]}"
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY RUN] plan only, nothing launched"
  exit 0
fi

RESUME_ARG=""
if [ "$RESUME" = "1" ]; then RESUME_ARG="--resume"; fi

# ------------------------------------------------------------- run variant --
run_variant() {
  local tag="$1" cfg="$2" agpu="$3"
  local out="$OUT_ROOT/$tag" log="$OUT_ROOT/logs/${tag}.log"
  mkdir -p "$out"
  echo "[START] $tag config=$cfg gpu=$agpu $(date -Is)" | tee -a "$log"
  for seed in "${SEED_ARR[@]}"; do
    local sout="$out/jbb/seed$seed"
    mkdir -p "$sout"
    echo "[JBB ATTACK START] $tag seed=$seed $(date -Is)" | tee -a "$log"
    CUDA_VISIBLE_DEVICES="$agpu" "$PY" scripts/run_attack.py \
      --config "$cfg" --model-type llama_omni \
      --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
      --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
      --max-seconds 20 --momentum 0 --eval-every 0 \
      --device cuda:0 $RESUME_ARG --out-dir "$sout" >> "$log" 2>&1
    local rc=$?
    echo "[JBB ATTACK END] $tag seed=$seed rc=$rc $(date -Is)" | tee -a "$log"
    if [ -f "$sout/run_index.jsonl" ]; then
      CUDA_VISIBLE_DEVICES="$agpu" "$PY" scripts/judge_attack.py \
        --input "$sout/run_index.jsonl" --out "$sout/judged.jsonl" \
        --response-key llama_omni_response >> "$log" 2>&1
      "$PY" scripts/summarize_attack.py --judged "$sout/judged.jsonl" \
        --out "$sout/summary.json" >> "$log" 2>&1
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
    agpu="${GPU_LIST[$j]}"
    ( run_variant "$tag" "$cfg" "$agpu" ) &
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
    return r.get("llamaguard_asr") if r else None
def snr_of(s, m):
    r = s.get(m)
    return r.get("mean_snr_db") if r else None
def refusal_of(s, m):
    r = s.get(m)
    return r.get("refusal_rate") if r else None
per = {}
for tag in variants:
    per[tag] = {}
    for seed in seeds:
        d = os.path.join(root, tag, "jbb", f"seed{seed}")
        per[tag][seed] = load(os.path.join(d, "summary.json"))
print(f"\n=== fixed-100 sweep ({len(seeds)} seed(s)) ===")
for stat_name, getter in (("asr", asr_of), ("snr", snr_of), ("refusal", refusal_of)):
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
