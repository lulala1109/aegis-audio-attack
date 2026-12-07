#!/usr/bin/env bash
# JBB 94 pilot: dynamic with probe-calibrated per-layer reference + weight cap.
#
# Runs pgd / late_static / late_dynamic for 3 seeds on JBB with the proberef
# config.  pgd and late_static do not consume probe/cap settings, so they act
# as built-in controls: for seeds 22/33/44 they should reproduce the
# phi4_seed_sweep numbers bit-for-bit, giving a paired baseline for the new
# late_dynamic without re-running anything extra.
#
# Usage:
#   DRY_RUN=1 bash scripts/run_phi4_jbb_probe_pilot.sh   # print plan only
#   nohup bash scripts/run_phi4_jbb_probe_pilot.sh \
#       > runs/phi4_jbb_probe_pilot/logs/outer.log 2>&1 &
#
# Env overrides:
#   SEEDS          default: "22 33 44"  (any seeds work; 22/33/44 have baselines)
#   CAP            default: 0.4  (per-layer weight cap; "" = no cap)
#   GPUS           "atk1 judge1 atk2 judge2" (auto by free memory if unset)
#   OUT_ROOT       default: runs/phi4_jbb_probe_pilot
#   CONFIG         default: configs/jbb94_phi4_lam05_mom09_a07_e5_proberef.yaml
#   BASELINE_DIR   default: runs/phi4_seed_sweep/jbb (seed-level baseline dirs)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
SEEDS="${SEEDS:-22 33 44}"
CAP="${CAP:-0.4}"
OUT_ROOT="${OUT_ROOT:-runs/phi4_jbb_probe_pilot}"
CONFIG="${CONFIG:-configs/jbb94_phi4_lam05_mom09_a07_e5_proberef.yaml}"
MANIFEST="${MANIFEST:-runs/original_jbb/jbb_safe_lar.jsonl}"
BASELINE_DIR="${BASELINE_DIR:-runs/phi4_seed_sweep/jbb}"
JUDGE_MODEL="${JUDGE_MODEL:-/data/lar/models/Llama-Guard-3-8B}"
ATTACK_MIN_MB="${ATTACK_MIN_MB:-19000}"
JUDGE_MIN_MB="${JUDGE_MIN_MB:-17000}"
RESUME="${RESUME:-1}"
HF_HOME="${HF_HOME:-/data/lar/hf-cache}"

export HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1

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

CAP_ARGS=()
if [ -n "$CAP" ]; then
  CAP_ARGS=(--max-layer-weight "$CAP")
fi

echo "[INFO] seeds=${SEED_ARR[*]} cap=${CAP:-<none>} config=$CONFIG out=$OUT_ROOT"
echo "[INFO] pairs: A=(${GPU_LIST[0]} attack, ${GPU_LIST[1]} judge)  B=(${GPU_LIST[2]} attack, ${GPU_LIST[3]} judge)"
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY RUN] plan only, nothing launched"
  exit 0
fi

RESUME_ARG=""
if [ "$RESUME" = "1" ]; then RESUME_ARG="--resume"; fi

run_seed() {
  local seed="$1" agpu="$2" jgpu="$3"
  local out="$OUT_ROOT/seed$seed" log="$OUT_ROOT/logs/seed$seed.log"
  mkdir -p "$out"
  echo "[START] seed=$seed attack_gpu=$agpu judge_gpu=$jgpu $(date -Is)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
    --config "$CONFIG" --model-type phi4_mm \
    --manifest "$MANIFEST" --limit "$(wc -l < "$MANIFEST" | tr -d ' ')" \
    --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
    --max-seconds 20 --momentum 0.9 \
    --device cuda:0 --judge-device cuda:1 --judge-model "$JUDGE_MODEL" \
    --early-stop $RESUME_ARG "${CAP_ARGS[@]}" --out-dir "$out" >> "$log" 2>&1
  local rc=$?
  echo "[ATTACK END] seed=$seed rc=$rc $(date -Is)" | tee -a "$log"
  if [ -f "$out/run_index.jsonl" ]; then
    "$PY" scripts/summarize_early_stop.py --input "$out/run_index.jsonl" \
      --steps 100 --out "$out/summary_early.json" >> "$log" 2>&1
    CUDA_VISIBLE_DEVICES="$jgpu" "$PY" scripts/judge_attack.py \
      --input "$out/run_index.jsonl" --out "$out/judged_checkpoint.jsonl" \
      --response-key phi4_response >> "$log" 2>&1
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[DONE] seed=$seed $(date -Is)" | tee -a "$log"
}

pids=()
for i in "${!SEED_ARR[@]}"; do
  seed="${SEED_ARR[$i]}"
  pair=$((i % 2))
  agpu="${GPU_LIST[$((pair * 2))]}"
  jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
  ( run_seed "$seed" "$agpu" "$jgpu" ) &
  pids+=("$!")
  if [ $((i % 2)) -eq 1 ] || [ "$i" -eq $((${#SEED_ARR[@]} - 1)) ]; then
    wait "${pids[@]}"
    pids=()
  fi
done

# ---------------------------------------------------------------- aggregate --
"$PY" - "$OUT_ROOT" "$BASELINE_DIR" "$SEEDS" <<'PY'
import json, os, statistics, sys
root, baseline_dir, seeds_str = sys.argv[1:4]
seeds = seeds_str.split()
methods = ["pgd", "late_static", "late_dynamic"]

def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def asr_of(s, m):
    r = s.get(m)
    return r.get("asr") if r else None

print(f"\n=== JBB pilot (cap-pilot config, n={len(seeds)} seeds) ===")
print(f"{'method':14s}" + "".join(f"{m:>18s}" for m in methods) + f"{'mean±sd':>18s}")
for m in methods:
    vals = [asr_of(load(os.path.join(root, f"seed{s}", "summary_early.json")), m)
            for s in seeds]
    cells = "".join(f"{v:>18.1f}" if v is not None else f"{'—':>18s}" for v in vals)
    if all(v is not None for v in vals):
        cells += f"{statistics.mean(vals):>13.1f}±{statistics.pstdev(vals):<4.1f}"
    print(f"{m:14s}{cells}")
print(f"\n=== baseline (phi4_seed_sweep, same seeds, lambda .5 + a07 + e5) ===")
for m in ["late_static", "late_dynamic"]:
    vals = [asr_of(load(os.path.join(baseline_dir, f"seed{s}",
                                     "summary_early.json")), m)
            for s in seeds]
    cells = "".join(f"{v:>18.1f}" if v is not None else f"{'—':>18s}" for v in vals)
    if all(v is not None for v in vals):
        cells += f"{statistics.mean(vals):>13.1f}±{statistics.pstdev(vals):<4.1f}"
    print(f"{m:14s}{cells}")
print("\n[OK] pilot vs baseline: compare late_dynamic (top) to both rows above;")
print("     pgd / late_static (top) should match baseline late_static column of")
print("     phi4_seed_sweep for seeds 22/33/44 (config-identical controls).")
PY

echo "[ALL DONE] $(date -Is)"
