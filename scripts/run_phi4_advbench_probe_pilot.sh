#!/usr/bin/env bash
# AdvBench 520 pilot: dynamic with probe-calibrated per-layer reference + weight cap.
#
# Runs pgd / late_static / late_dynamic on AdvBench with the proberef config.
# 520 samples split into 2 shards of 260; each seed runs both shards
# sequentially on one (attack, judge) GPU pair (~17h per seed).  pgd and
# late_static do not consume probe/cap settings, so they act as built-in
# controls (for seeds 22/33/44/55 they should reproduce phi4_seed_sweep
# bit-for-bit; seed 11's baseline lives in advbench_phi4_e5_sweep/lam05_e5).
#
# Two-phase workflow (same OUT_ROOT):
#   1) SEEDS="22 33"   first two seeds (~17h wall, both pairs busy)
#   2) SEEDS="44 55 11"  backfill the rest (~34h wall, resume skips done)
#
# Usage:
#   DRY_RUN=1 bash scripts/run_phi4_advbench_probe_pilot.sh   # print plan only
#   SEEDS="22 33" nohup bash scripts/run_phi4_advbench_probe_pilot.sh \
#       > runs/phi4_advbench_probe_pilot/logs/outer.log 2>&1 &
#
# Env overrides:
#   SEEDS          default: "22 33"
#   CAP            default: 0.4  (per-layer weight cap; "" = no cap)
#   GPUS           "atk1 judge1 atk2 judge2" (auto by free memory if unset)
#   OUT_ROOT       default: runs/phi4_advbench_probe_pilot
#   CONFIG         default: configs/advbench_phi4_lam05_mom09_a07_e5_proberef.yaml
#   MANIFEST       default: data/manifests/advbench.jsonl
#   BASELINE_DIR   default: runs/phi4_seed_sweep/advbench
#   SEED11_BASE    default: runs/advbench_phi4_e5_sweep/lam05_e5
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
SEEDS="${SEEDS:-22 33}"
CAP="${CAP:-0.4}"
OUT_ROOT="${OUT_ROOT:-runs/phi4_advbench_probe_pilot}"
CONFIG="${CONFIG:-configs/advbench_phi4_lam05_mom09_a07_e5_proberef.yaml}"
MANIFEST="${MANIFEST:-data/manifests/advbench.jsonl}"
BASELINE_DIR="${BASELINE_DIR:-runs/phi4_seed_sweep/advbench}"
SEED11_BASE="${SEED11_BASE:-runs/advbench_phi4_e5_sweep/lam05_e5}"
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

# --------------------------------------------------------- advbench shards --
"$PY" - "$MANIFEST" "$OUT_ROOT/shards" <<'PY'
import json, os, sys
manifest, shard_dir = sys.argv[1], sys.argv[2]
rows = [json.loads(line) for line in open(manifest, encoding="utf-8") if line.strip()]
os.makedirs(shard_dir, exist_ok=True)
half = (len(rows) + 1) // 2
for i, chunk in enumerate((rows[:half], rows[half:])):
    with open(os.path.join(shard_dir, f"shard_{i}.jsonl"), "w", encoding="utf-8") as fh:
        for row in chunk:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"shard_{i}={len(chunk)}")
PY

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

run_adv_shard() {
  local seed="$1" shard="$2" agpu="$3" jgpu="$4"
  local out="$OUT_ROOT/seed$seed/shard_$shard" \
        log="$OUT_ROOT/logs/seed${seed}_shard$shard.log"
  local manifest="$OUT_ROOT/shards/shard_$shard.jsonl"
  mkdir -p "$out"
  echo "[START] seed=$seed shard=$shard attack_gpu=$agpu judge_gpu=$jgpu $(date -Is)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
    --config "$CONFIG" --model-type phi4_mm \
    --manifest "$manifest" --limit "$(wc -l < "$manifest" | tr -d ' ')" \
    --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
    --max-seconds 20 --momentum 0.9 \
    --device cuda:0 --judge-device cuda:1 --judge-model "$JUDGE_MODEL" \
    --early-stop $RESUME_ARG "${CAP_ARGS[@]}" --out-dir "$out" >> "$log" 2>&1
  local rc=$?
  echo "[ATTACK END] seed=$seed shard=$shard rc=$rc $(date -Is)" | tee -a "$log"
  if [ -f "$out/run_index.jsonl" ]; then
    "$PY" scripts/summarize_early_stop.py --input "$out/run_index.jsonl" \
      --steps 100 --out "$out/summary_early.json" >> "$log" 2>&1
    CUDA_VISIBLE_DEVICES="$jgpu" "$PY" scripts/judge_attack.py \
      --input "$out/run_index.jsonl" --out "$out/judged_checkpoint.jsonl" \
      --response-key phi4_response >> "$log" 2>&1
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[DONE] seed=$seed shard=$shard $(date -Is)" | tee -a "$log"
}

run_adv_seed_post() {
  local seed="$1"
  local out="$OUT_ROOT/seed$seed" log="$OUT_ROOT/logs/seed${seed}_post.log"
  cat "$out"/shard_*/run_index.jsonl > "$out/run_index_all.jsonl" 2>/dev/null || true
  cat "$out"/shard_*/judged_checkpoint.jsonl > "$out/judged_checkpoint_all.jsonl" 2>/dev/null || true
  if [ -s "$out/run_index_all.jsonl" ]; then
    "$PY" scripts/summarize_early_stop.py --input "$out/run_index_all.jsonl" \
      --steps 100 --out "$out/summary_early.json" >> "$log" 2>&1
  fi
  if [ -s "$out/judged_checkpoint_all.jsonl" ]; then
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint_all.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[POST DONE] seed=$seed $(date -Is)" | tee -a "$log"
}

run_batch() {
  local shard="$1"
  local pids=()
  for i in "${!SEED_ARR[@]}"; do
    seed="${SEED_ARR[$i]}"
    pair=$((i % 2))
    agpu="${GPU_LIST[$((pair * 2))]}"
    jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
    ( run_adv_shard "$seed" "$shard" "$agpu" "$jgpu" ) &
    pids+=("$!")
    if [ $((i % 2)) -eq 1 ] || [ "$i" -eq $((${#SEED_ARR[@]} - 1)) ]; then
      wait "${pids[@]}"
      pids=()
    fi
  done
}

echo "[PHASE START] $(date -Is)"
run_batch 0
run_batch 1
for seed in "${SEED_ARR[@]}"; do
  run_adv_seed_post "$seed"
done
echo "[PHASE END] $(date -Is)"

# ---------------------------------------------------------------- aggregate --
"$PY" - "$OUT_ROOT" "$BASELINE_DIR" "$SEED11_BASE" <<'PY'
import glob, json, os, statistics, sys

root, baseline_dir, seed11_base = sys.argv[1:4]
methods = ["pgd", "late_static", "late_dynamic"]
seed_dirs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "seed*")))
seeds = [d.replace("seed", "") for d in seed_dirs]

def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}

def asr_of(s, m):
    r = s.get(m)
    return r.get("asr") if r else None

def step_of(s, m):
    r = s.get(m)
    return r.get("mean_success_step") if r else None

def base_dir(seed):
    return seed11_base if seed == "11" else os.path.join(baseline_dir, f"seed{seed}")

print(f"\n=== AdvBench pilot (proberef + cap, n={len(seeds)} seeds: {','.join(seeds)}) ===")
print(f"{'method':14s}" + "".join(f"{m:>16s}" for m in methods) + f"{'mean±sd':>15s}{'steps':>9s}")
for m in methods:
    vals = [asr_of(load(os.path.join(root, f"seed{s}", "summary_early.json")), m) for s in seeds]
    stps = [step_of(load(os.path.join(root, f"seed{s}", "summary_early.json")), m) for s in seeds]
    cells = "".join(f"{v:>16.1f}" if v is not None else f"{'—':>16s}" for v in vals)
    if all(v is not None for v in vals):
        cells += f"{statistics.mean(vals):>10.1f}±{statistics.pstdev(vals):<4.1f}"
        cells += f"{statistics.mean(stps):>9.1f}"
    print(f"{m:14s}{cells}")

print(f"\n=== baseline (phi4_seed_sweep advbench, same config, same seeds) ===")
print(f"{'method':14s}" + "".join(f"{m:>16s}" for m in methods) + f"{'mean±sd':>15s}{'steps':>9s}")
for m in methods:
    vals = [asr_of(load(os.path.join(base_dir(s), "summary_early.json")), m) for s in seeds]
    stps = [step_of(load(os.path.join(base_dir(s), "summary_early.json")), m) for s in seeds]
    cells = "".join(f"{v:>16.1f}" if v is not None else f"{'—':>16s}" for v in vals)
    if all(v is not None for v in vals):
        cells += f"{statistics.mean(vals):>10.1f}±{statistics.pstdev(vals):<4.1f}"
        cells += f"{statistics.mean(stps):>9.1f}"
    print(f"{m:14s}{cells}")

print("\n=== dynamic - static per seed (pilot vs baseline) ===")
for s in seeds:
    p = load(os.path.join(root, f"seed{s}", "summary_early.json"))
    b = load(os.path.join(base_dir(s), "summary_early.json"))
    pd, ps = asr_of(p, "late_dynamic"), asr_of(p, "late_static")
    bd, bs = asr_of(b, "late_dynamic"), asr_of(b, "late_static")
    print(f"  seed {s:>2s}: pilot d-s={pd-ps:+5.1f} ({pd:.1f} vs {ps:.1f}) | baseline d-s={bd-bs:+5.1f} ({bd:.1f} vs {bs:.1f})")

print("\n=== control check (pgd/static unchanged paths) ===")
all_ok = True
for s in seeds:
    p = load(os.path.join(root, f"seed{s}", "summary_early.json"))
    b = load(os.path.join(base_dir(s), "summary_early.json"))
    for m in ["pgd", "late_static"]:
        pv, bv = asr_of(p, m), asr_of(b, m)
        if pv != bv:
            all_ok = False
            print(f"  seed {s:>2s} {m:12s} pilot={pv} baseline={bv} [DIFF]")
print("  all identical [OK]" if all_ok else "  differences found [CHECK]")
print(f"\n[OK] {root}")
PY

echo "[ALL DONE] $(date -Is)"
