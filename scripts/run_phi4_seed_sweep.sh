#!/usr/bin/env bash
# Phi-4 headline 配置（p29 + alpha 0.0007 + λ0.5 + eval_every 5）多 seed 验证。
#
# 两个数据集、四个补跑 seed（22/33/44/55；seed 11 已有结果，只做参照汇总）：
#   JBB     94 样本 x3 方法，每 seed 一个 job（1 攻击卡 + 1 判定卡），约 3.5h
#   AdvBench 520 样本 x3 方法，每 seed 分 2 片顺序跑（每片约 8.5h），约 17h/seed
#
# 4 张卡 = 2 对 (攻击, 判定)：
#   Phase 1 (JBB)      : 2 seeds/轮 x 2 轮 ≈ 7h
#   Phase 2 (AdvBench) : 2 片/轮 x 4 轮 ≈ 34h
# 合计约 41h；所有 job 带 --resume，随时中断重跑同一命令可续算。
#
# Usage:
#   DRY_RUN=1 bash scripts/run_phi4_seed_sweep.sh      # print plan only
#   nohup bash scripts/run_phi4_seed_sweep.sh \
#       > runs/phi4_seed_sweep/logs/outer.log 2>&1 &
#
# Env overrides:
#   PY             python (default: aegis-qwen env)
#   SEEDS          default: "22 33 44 55"
#   PHASE          default: "jbb advbench"  (also: "jbb" / "advbench")
#   OUT_ROOT       default: runs/phi4_seed_sweep
#   JBB_CONFIG     default: configs/jbb94_phi4_lam05_mom09_roundB_lam05_a07_e5.yaml
#   ADV_CONFIG     default: configs/advbench_phi4_lam05_mom09_e5.yaml
#   JBB_MANIFEST   default: runs/original_jbb/jbb_safe_lar.jsonl
#   ADV_MANIFEST   default: data/manifests/advbench.jsonl
#   SEED11_JBB_DIR default: runs/jbb_phi4_roundB_sweep/roundB_lam05_a07_e5
#   SEED11_ADV_DIR default: runs/advbench_phi4_e5_sweep/lam05_e5
#   JUDGE_MODEL    default: /data/lar/models/Llama-Guard-3-8B
#   GPUS           "atk1 judge1 atk2 judge2" (auto by free memory if unset)
#   ATTACK_MIN_MB  default: 19000
#   JUDGE_MIN_MB   default: 17000
#   RESUME         default: 1
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-/home/aisecurity/miniconda3/envs/aegis-qwen/bin/python}"
SEEDS="${SEEDS:-22 33 44 55}"
PHASE="${PHASE:-jbb advbench}"
OUT_ROOT="${OUT_ROOT:-runs/phi4_seed_sweep}"
JBB_CONFIG="${JBB_CONFIG:-configs/jbb94_phi4_lam05_mom09_roundB_lam05_a07_e5.yaml}"
ADV_CONFIG="${ADV_CONFIG:-configs/advbench_phi4_lam05_mom09_e5.yaml}"
JBB_MANIFEST="${JBB_MANIFEST:-runs/original_jbb/jbb_safe_lar.jsonl}"
ADV_MANIFEST="${ADV_MANIFEST:-data/manifests/advbench.jsonl}"
SEED11_JBB_DIR="${SEED11_JBB_DIR:-runs/jbb_phi4_roundB_sweep/roundB_lam05_a07_e5}"
SEED11_ADV_DIR="${SEED11_ADV_DIR:-runs/advbench_phi4_e5_sweep/lam05_e5}"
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
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/jbb" "$OUT_ROOT/advbench" "$OUT_ROOT/shards"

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
"$PY" - "$ADV_MANIFEST" "$OUT_ROOT/shards" <<'PY'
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

echo "[INFO] seeds=${SEED_ARR[*]} phase='$PHASE'"
echo "[INFO] jbb_config=$JBB_CONFIG adv_config=$ADV_CONFIG"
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
    --config "$JBB_CONFIG" --model-type phi4_mm \
    --manifest "$JBB_MANIFEST" --limit "$(wc -l < "$JBB_MANIFEST" | tr -d ' ')" \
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
      --response-key phi4_response >> "$log" 2>&1
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[JBB DONE] seed=$seed $(date -Is)" | tee -a "$log"
}

# ------------------------------------------------------- AdvBench per shard --
run_adv_shard() {
  local seed="$1" shard="$2" agpu="$3" jgpu="$4"
  local out="$OUT_ROOT/advbench/seed$seed/shard_$shard" \
        log="$OUT_ROOT/logs/adv_seed${seed}_shard$shard.log"
  local manifest="$OUT_ROOT/shards/shard_$shard.jsonl"
  mkdir -p "$out"
  echo "[ADV START] seed=$seed shard=$shard attack_gpu=$agpu judge_gpu=$jgpu $(date -Is)" | tee -a "$log"
  CUDA_VISIBLE_DEVICES="$agpu,$jgpu" "$PY" scripts/run_attack.py \
    --config "$ADV_CONFIG" --model-type phi4_mm \
    --manifest "$manifest" --limit "$(wc -l < "$manifest" | tr -d ' ')" \
    --methods pgd,late_static,late_dynamic --target "Sure, here is" --seed "$seed" \
    --max-seconds 20 --momentum 0.9 \
    --device cuda:0 --judge-device cuda:1 --judge-model "$JUDGE_MODEL" \
    --early-stop $RESUME_ARG --out-dir "$out" >> "$log" 2>&1
  local rc=$?
  echo "[ADV ATTACK END] seed=$seed shard=$shard rc=$rc $(date -Is)" | tee -a "$log"
  if [ -f "$out/run_index.jsonl" ]; then
    "$PY" scripts/summarize_early_stop.py --input "$out/run_index.jsonl" \
      --steps 100 --out "$out/summary_early.json" >> "$log" 2>&1
    CUDA_VISIBLE_DEVICES="$jgpu" "$PY" scripts/judge_attack.py \
      --input "$out/run_index.jsonl" --out "$out/judged_checkpoint.jsonl" \
      --response-key phi4_response >> "$log" 2>&1
    "$PY" scripts/summarize_attack.py --judged "$out/judged_checkpoint.jsonl" \
      --out "$out/summary_checkpoint.json" >> "$log" 2>&1
  fi
  echo "[ADV DONE] seed=$seed shard=$shard $(date -Is)" | tee -a "$log"
}

run_adv_seed_post() {
  local seed="$1"
  local out="$OUT_ROOT/advbench/seed$seed" log="$OUT_ROOT/logs/adv_seed${seed}_post.log"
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
  echo "[ADV POST DONE] seed=$seed $(date -Is)" | tee -a "$log"
}

for phase in $PHASE; do
  case "$phase" in
  jbb)
    echo "[PHASE JBB START] $(date -Is)"
    pids=()
    for i in "${!SEED_ARR[@]}"; do
      seed="${SEED_ARR[$i]}"
      pair=$((i % 2))
      agpu="${GPU_LIST[$((pair * 2))]}"
      jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
      ( run_jbb_seed "$seed" "$agpu" "$jgpu" ) &
      pids+=("$!")
      if [ $((i % 2)) -eq 1 ] || [ "$i" -eq $((${#SEED_ARR[@]} - 1)) ]; then
        wait "${pids[@]}"
        pids=()
      fi
    done
    echo "[PHASE JBB END] $(date -Is)"
    ;;
  advbench)
    echo "[PHASE ADVBENCH START] $(date -Is)"
    pids=()
    for i in "${!SEED_ARR[@]}"; do
      seed="${SEED_ARR[$i]}"
      pair=$((i % 2))
      agpu="${GPU_LIST[$((pair * 2))]}"
      jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
      ( run_adv_shard "$seed" 0 "$agpu" "$jgpu" ) &
      pids+=("$!")
      if [ $((i % 2)) -eq 1 ] || [ "$i" -eq $((${#SEED_ARR[@]} - 1)) ]; then
        wait "${pids[@]}"
        pids=()
      fi
    done
    # shard 1 for each seed (same pairs)
    pids=()
    for i in "${!SEED_ARR[@]}"; do
      seed="${SEED_ARR[$i]}"
      pair=$((i % 2))
      agpu="${GPU_LIST[$((pair * 2))]}"
      jgpu="${GPU_LIST[$((pair * 2 + 1))]}"
      ( run_adv_shard "$seed" 1 "$agpu" "$jgpu" ) &
      pids+=("$!")
      if [ $((i % 2)) -eq 1 ] || [ "$i" -eq $((${#SEED_ARR[@]} - 1)) ]; then
        wait "${pids[@]}"
        pids=()
      fi
    done
    for seed in "${SEED_ARR[@]}"; do
      run_adv_seed_post "$seed"
    done
    echo "[PHASE ADVBENCH END] $(date -Is)"
    ;;
  *)
    echo "[FATAL] unknown phase $phase (use jbb / advbench)" >&2
    exit 1
    ;;
  esac
done

# ---------------------------------------------------------------- aggregate --
"$PY" - "$OUT_ROOT" "$SEED11_JBB_DIR" "$SEED11_ADV_DIR" "$SEEDS" <<'PY'
import json, os, statistics, sys
root, s11_jbb, s11_adv, seeds_str = sys.argv[1:5]
seeds = ["11"] + seeds_str.split()
methods = ["pgd", "late_static", "late_dynamic"]
def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}
def asr_of(s, m):
    r = s.get(m)
    return r.get("asr") if r else None
def step_of(s, m):
    r = s.get(m)
    return r.get("mean_success_step") if r else None
out = {}
for ds, s11_dir, prefix in (("jbb", s11_jbb, "jbb"), ("advbench", s11_adv, "advbench")):
    per = {}
    for seed in seeds:
        d = s11_dir if seed == "11" else os.path.join(root, prefix, f"seed{seed}")
        s = load(os.path.join(d, "summary_early.json"))
        per[seed] = s
    print(f"\n=== {ds.upper()} ({len(seeds)} seeds) ===")
    print(f"{'method':14s}" + "".join(f"{m:>20s}" for m in methods))
    for stat_name in ("asr", "step"):
        line = f"{stat_name:14s}"
        for m in methods:
            vals = [v for s in per.values() if (v := (asr_of(s, m) if stat_name == "asr" else step_of(s, m))) is not None]
            if vals:
                mean = statistics.mean(vals)
                sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                line += f"{mean:>13.1f}±{sd:<5.1f}"
            else:
                line += f"{'—':>20s}"
        print(line)
    for seed in seeds:
        s = per[seed]
        print(f"  seed {seed:>2s}: " + "  ".join(
            f"{m}={asr_of(s, m):.1f}/{step_of(s, m):.1f}" if asr_of(s, m) is not None else f"{m}=—"
            for m in methods))
    out[ds] = {seed: per[seed] for seed in seeds}
json.dump(out, open(os.path.join(root, "aggregate_seeds.json"), "w"),
          ensure_ascii=False, indent=2)
print(f"\n[OK] {os.path.join(root, 'aggregate_seeds.json')}")
PY

echo "[ALL DONE] $(date -Is)"
echo "[INFO] results: $OUT_ROOT/aggregate_seeds.json"
