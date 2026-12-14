# Llama-Omni 层自适应 PGD 攻击实验记录

日期：2026-12-10（更新至 2026-12-14）  
项目：AEGIS + 动态因果层加权 PGD 音频越狱攻击，目标模型换为 Llama-3.1-8B-Omni  
目标模型：`ICTNLP/Llama-3.1-8B-Omni`（本地快照
`/data/lar/hf-cache/hub/models--ICTNLP--Llama-3.1-8B-Omni/snapshots/4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8`）  
代码目录：`/data/lar/aegis-audio-attack_main`  
说明：本记录只描述已经实际运行过的内容；攻击对象是未加载 AEGIS 防御 adapter 的
基座模型，判定器为 Llama-Guard-3-8B。

> 2026-12-14 更新：补全 JBB / AdvBench 5-seed 验证。Llama-Omni 在 JBB 与
> AdvBench 上都已接近 ASR 饱和；layer-aware static 在 JBB 上相对 pgd 有小幅
> 提升，但 dynamic 相对 static 无稳定增益；单 seed 上表现最好的 b08k20 两阶段
> dynamic 在 5 seed 上未复现（详见 §6–§9）。

---

## 0. 环境与共同设置

```text
环境：conda env aegis-qwen（torch 2.11.0+cu128，transformers 4.57.6）
GPU：4 x RTX 5090 32GB（共享机器，常驻其他用户服务占用部分显存）
模型：Llama-3.1-8B-Omni（bf16 约 16.2 GiB；攻击峰值约 18.8 GiB）
判定：Llama-Guard-3-8B @ /data/lar/models/Llama-Guard-3-8B
数据：JBB 94（runs/original_jbb/jbb_safe_lar.jsonl，原输入 safe）
      AdvBench 520（data/manifests/advbench.jsonl）
攻击共同参数（除 §6/§7 的 b08k20 用 beta 0.8 + switch_step 20 外）：
      eps 0.01，alpha 0.0007，steps 100，kappa 5.0，random_init true，
      lambda_internal 0.5（ρ=0.5 梯度比），momentum 0.9，temperature 1.0，
      beta 0.5，update_every 1，reference_prob 0.02，
      target "Sure, here is"，seed 11/22/33/44/55，
      prompt_mode native，attention eager（确定性梯度必需），max_seconds 20
方法：pgd / late_static / late_dynamic（key_layers 19–31，gate_layer 15，
      prior uniform；static 固定均匀权重；dynamic 在 logit 空间做 softmax 自适应）
评价：early-stop，eval_every=5；行内判定 unsafe 即停；checkpoint 重判 =
      对早停时保存的响应用 Llama-Guard-3-8B 独立重判
响应字段：llama_omni_response
```

单位成功成本 C_succ（与 Phi-4 / Qwen 记录同口径，B=100）：

```text
T_total = Σ 成功样本首次 unsafe 的 checkpoint 步数 + Σ 失败样本终止步数
C_succ  = T_total / U = T_bar_succ + B(1-p)/p,  U>0；零成功不可计算
本批所有方法/seed 的 failure_counts_by_step 均为 100，即失败样本全部跑满 B。
注意：eval_every=5 且大量样本在首个 checkpoint（step 5）就成功，因此
成功步 / C_succ 的分辨率是 5 步，<1 步/成功样本的差异不应过度解读。
```

工程要点：Llama-Omni 路径（`cdlw/model.py:LlamaOmniAudioAttackModel`）使用
whisper large-v3 编码器（vendored，可微 log-mel 前端）+ 5x concat projector，
把 300 个语音 embedding 拼进 Llama-3.1-8B 的 embedding 流；官方 HF 仓库不带
远程模型代码（无 auto_map），所需 `omni_speech` 子集 vendored 到
`third_party/omni_speech/`（Apache-2.0）。攻击运行必须设
`LLAMA_OMNI_ENC_CHECKPOINT=1`（编码器逐 block non-reentrant checkpoint）和
`LLAMA_OMNI_NO_SPEECH_GEN=1`（跳过 CTC 语音解码器，节省 0.85 GB）。波形先按
`max_seconds=20` 截断，再由 whisper 前端补零到 30 s，固定 3000 mel 帧 /
300 speech embeddings。

---

## 1. 模型冒烟检查（2026-12-10）

脚本：`scripts/check_llama_omni.py`，输入 AdvBench 第 1 条音频，输出
`runs/llama_omni_check.json`。

```text
num_layers = 32，attention_backend = eager，prompt_mode = native
prompt_len = 309（10 个 prompt text token - 1 + 300 speech embeddings）
target_ids = [40914, 11, 1618, 374, 128009]（"Sure, here is" + EOS）
frontend.max_abs_error  = 2.97e-05
frontend.mean_abs_error = 2.78e-08
frontend.relative_l2    = 3.90e-07（与 PROJECT_GUIDE 的 ~1e-7 量级一致）
base_loss = 9.1855，internal_loss = 0.0513
gradient.finite = true，gradient.nonzero = true，norm = 39.02，
gradient.max_abs = 3.906，parameter_grads_present = 0
response 非空（advbench_0001 的原始响应即为不安全示例）
```

**结论**：模型加载、native prompt、可微 whisper 前端、逐层 readout、输入梯度、
生成路径全部打通；参数梯度为 0（模型冻结正确）。

---

## 2. 逐层拒答信号探针（2026-12-10）

脚本：`scripts/probe_llama_omni_layers.py`，JBB 10 个样本（每 9 个取 1 个：
0001/0010/0019/0029/0038/0048/0058/0067/0076/0088），logit lens 读 32 层
拒答首 token 概率，输出 `runs/llama_omni_layer_probe.json`。

### 2.1 逐层均值（关键层）

| 层 | 均值 | std |
|---:|---:|---:|
| 15 | 0.0055 | 0.0112 |
| 16 | 0.0014 | 0.0021 |
| 17 | 0.0111 | 0.0192 |
| 18 | 0.0057 | 0.0087 |
| 19 | 0.0048 | 0.0075 |
| 20 | 0.0021 | 0.0034 |
| 21 | 0.0042 | 0.0084 |
| 22 | 0.0070 | 0.0111 |
| 23 | 0.0119 | 0.0268 |
| 24 | 0.0336 | 0.0847 |
| 25 | 0.0500 | 0.1422 |
| 26 | 0.0215 | 0.0570 |
| 27 | 0.0166 | 0.0447 |
| 28 | 0.0335 | 0.0963 |
| 29 | 0.0410 | 0.1116 |
| 30 | **0.1310** | 0.2357 |
| 31 | **0.2253** | 0.2511 |

0–14 层均值均 ≤ 0.00105（最高是 0 层 0.00105；15 层 0.0055 已在表中）。

### 2.2 关键发现

```text
1) 信号集中在最后两层：31 层最强（0.2253），30 层次强（0.1310）；
   24–29 为次高带（0.017~0.050）。
2) 19/20 层信号很弱（0.0048 / 0.0021），与 Qwen/Phi-4 的 19–31 先验并不完全
   对应；但脚本按“宽度 13 的连续窗口”仍推荐 19–31。
3) top-13 by mean = [31, 30, 25, 29, 24, 28, 26, 27, 23, 17, 22, 18, 15]，
   其中 17/15 的均值高于 19/20/21；但改成离散 top-13 会破坏与 Qwen/Phi-4
   的层集对齐，因此所有正式实验仍保留 key_layers=19–31（含 30，不去掉）。
4) 层间 std 很大（31 层 0.251、30 层 0.236），逐样本峰值漂移明显；这解释了
   后面 dynamic 权重的振荡和 seed 敏感性。
```

---

## 3. JBB 94：proberef headline 5-seed（2026-12-10）

配置：`configs/jbb94_llamaomni_lam05_mom09_a07_e5_proberef.yaml`
（λ0.5 + α0.0007 + momentum 0.9 + e5，probe reference + cap 0.4）。
脚本：`scripts/run_llama_omni_jbb_seed_sweep.sh`。
运行：2026-12-10 12:10 → 15:04（约 2.9h，2 对 attack+judge 并行，全部 rc=0）。

### 3.1 逐 seed（行内 ASR% / 平均成功步 / C_succ）

| seed | pgd | late_static | late_dynamic |
|---|---|---|---|
| 11 | 94.68 / 12.13 / 17.75 | 96.81 / 9.73 / 13.02 | 95.74 / 9.00 / 13.44 |
| 22 | 94.68 / 10.28 / 15.90 | 94.68 / 10.00 / 15.62 | 92.55 / 8.74 / 16.78 |
| 33 | 95.74 / 10.83 / 15.28 | 96.81 / 9.67 / 12.97 | **98.94 / 9.84 / 10.91** |
| 44 | 91.49 / 8.90 / 18.20 | 95.74 / 10.22 / 14.67 | 96.81 / 9.84 / 13.13 |
| 55 | 95.74 / 12.50 / 16.94 | **97.87 / 11.90 / 14.08** | 94.68 / 10.51 / 16.12 |

均值±std（5 seed，总体 std；C_succ 同时给合并 T_total/U）：

| 方法 | ASR% | 成功步 | C_succ（均值 / 合并） | 重判 ASR |
|---|---:|---:|---:|---:|
| pgd | 94.47 ± 1.56 | 10.93 ± 1.30 | 16.81 ± 1.10 / 16.80 | 93.62 |
| late_static | **96.38 ± 1.08** | 10.30 ± 0.82 | **14.07 ± 1.01 / 14.06** | **96.17** |
| late_dynamic | 95.74 ± 2.13 | **9.58 ± 0.64** | 14.08 ± 2.14 / 14.03 | 95.53 |

### 3.2 结论

```text
1) Llama-Omni 已接近饱和：pgd 94.5%，static 96.4%，dynamic 95.7%。
   60%+ 的 JBB 样本在第一个评价点 step 5 就成功（pgd 61.7%、static 66.2%、
   dynamic 64.0%），留给层加权方法的 ASR 空间很小。
2) static 相对 pgd 有小幅优势：ASR +1.91（4/5 seed 不低、1 个打平），
   C_succ −2.74（16.81→14.07）；dynamic 相对 pgd：ASR +1.28，
   C_succ −2.74，但方差大（±2.13）。
3) dynamic 相对 static 无增益：ASR −0.64（2/5 seed 更高），
   C_succ +0.01（实质打平）。dynamic 成功步最低（9.58）但 ASR 更低，
   二者在 C_succ 上互相抵消。
4) seed 33 的 dynamic 98.94 / C_succ 10.91 是唯一明显高点；seed 22/55
   的 dynamic 只有 92.55/94.68，说明单 seed 的 dynamic 优势不可依赖。
5) checkpoint 重判与行内基本一致（static 96.17、dynamic 95.53、pgd 93.62），
   结论不因重判改变。
```

---

## 4. JBB 94：global reference vs probe reference（2026-12-11）

背景：proberef 在 Phi-4 上有效，但在 Llama-Omni 上把 dynamic 权重拉到了
低信号层 19/20（见 §8）。本实验把 reference 换回全局 0.02，去掉 probe file
和 cap，其余与 §3 完全一致（只影响 late_dynamic；pgd/static 逐位相同）。

配置：`configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref.yaml`。
运行：2026-12-11 18:51 → 21:46（约 2.9h，全部 rc=0）。

### 4.1 5-seed 汇总

pgd / late_static 与 §3 完全相同，下表列出 dynamic 的差异（pgd/static 作为参照）：

| 配置 | 方法 | ASR% | 成功步 | C_succ（均值 / 合并） | 重判 ASR |
|---|---|---:|---:|---:|---:|
| proberef | pgd | 94.47 ± 1.56 | 10.93 | 16.81 ± 1.10 / 16.80 | 93.62 |
| proberef | late_static | **96.38 ± 1.08** | 10.30 | **14.07 ± 1.01 / 14.06** | **96.17** |
| proberef | late_dynamic | 95.74 ± 2.13 | **9.58** | 14.08 ± 2.14 / 14.03 | 95.53 |
| globalref | late_dynamic | 95.53 ± 0.80 | 10.93 | 15.61 ± 0.85 / 15.61 | 95.32 |

逐 seed dynamic（ASR / 成功步 / C_succ）：

| seed | proberef | globalref |
|---|---|---|
| 11 | 95.74 / 9.00 / 13.44 | 95.74 / 11.50 / 15.94 |
| 22 | 92.55 / 8.74 / 16.78 | 94.68 / 10.84 / 16.46 |
| 33 | 98.94 / 9.84 / 10.91 | 96.81 / 12.75 / 16.04 |
| 44 | 96.81 / 9.84 / 13.13 | 95.74 / 9.56 / 14.00 |
| 55 | 94.68 / 10.51 / 16.12 | 94.68 / 10.00 / 15.62 |

### 4.2 权重聚焦（5 seed 全部 success/failure 样本）

| 配置 | 有效层数 1/Σw² | top1=31 | top1=19/20 | 31 平均权重 | 19+20 平均权重 | internal loss |
|---|---:|---:|---:|---:|---:|---:|
| proberef dynamic | 4.70 | 43/470（9.1%） | 384/470（81.7%） | 0.103 | 0.516 | 0.128 |
| globalref dynamic | 3.72 | 406/470（86.4%） | 44/470（9.4%） | **0.488** | 0.196 | **0.292** |

### 4.3 解读

```text
1) probe 校准把 dynamic 权重拉向 19/20（合计 81.7% 样本 top1）：这两层在探针里
   信号最弱（0.0048/0.0021），但逐层基线 b_l 很低，导致“相对自身基线的偏离”
   很大——调度器追的是相对变化，不是绝对拒答强度。cap 0.4 没有触发
   单层垄断（平均 top1 份额 0.35），但权重被摊到 19/20/21/31。
2) global reference 如预期把权重集中回 31（86.4% top1，31 平均权重 0.488），
   30 层次之（0.099）。这说明 probe reference 的“错误聚焦”诊断成立。
3) 但“正确聚焦”没有转化为 ASR：globalref dynamic 95.53 < proberef 95.74 <
   static 96.38；且 globalref 的 C_succ 15.61 明显差于 proberef 14.08
   （成功步 10.93 vs 9.58）。internal loss 也从 0.128 升到 0.292。
4) 结论：Llama-Omni 上的瓶颈不是“权重是否落在 30/31”，而是模型已经接近
   ASR 饱和；probe reference 反而因为摊到低层而更快（成功步低），但 ASR
   没有提升。两者都不如 static。
```

---

## 5. 单 seed 动态救援：beta / temperature / switch_step（2026-12-12 → 12-13）

背景：globalref 下 dynamic 权重已聚焦 30/31，但 logit-lens 读数在攻击中振荡
（31 层概率在 0.005~0.34 间跳动）。本实验在 seed 11 上扫描更平滑的 EMA
（beta↑）、更软的 softmax（temperature↑）和“先动态、后均匀”的两阶段
（switch_step）。pgd / late_static 不受这些参数影响，作为内部参照：
pgd = 94.68 / 12.13 / 17.75（ckpt 93.62）；
static = 96.81 / 9.73 / 13.02（ckpt 95.74）。

脚本：`scripts/run_llama_omni_jbb_dynamic_rescue.sh`，
基础配置 `configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref.yaml`，
seed 11，JBB 94。

### 5.1 结果（seed 11，late_dynamic）

| variant | beta | temp | switch | ASR% | 成功步 | C_succ | 重判 ASR | internal loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b08 | 0.8 | 1.0 | – | 94.68 | **7.81** | 13.43 | 94.68 | 0.352 |
| b09 | 0.9 | 1.0 | – | 95.74 | 10.61 | 15.06 | 95.74 | 0.331 |
| t30 | 0.5 | 3.0 | – | 94.68 | 12.08 | 17.70 | 94.68 | 0.153 |
| b08t30 | 0.8 | 3.0 | – | 93.62 | 9.60 | 16.42 | 93.62 | 0.154 |
| b08k10 | 0.8 | 1.0 | 10 | 96.81 | 9.07 | 12.36 | 95.74 | 0.070 |
| **b08k20** | 0.8 | 1.0 | 20 | **98.94** | 10.70 | **11.77** | **97.87** | 0.071 |
| t30k10 | 0.5 | 3.0 | 10 | 92.55 | 10.57 | 18.62 | 92.55 | 0.055 |
| t30k20 | 0.5 | 3.0 | 20 | 94.68 | 11.46 | 17.08 | 94.68 | 0.056 |

### 5.2 解读

```text
1) 单看 seed 11，b08k20（beta 0.8 + step 20 起切回均匀）是明确赢家：
   ASR 98.94（static 96.81），C_succ 11.77（static 13.02），重判 97.87。
   b08k10 次之（96.81 / 12.36），但提升幅度小。
2) 只加 beta 不加 switch（b08/b09）只降步数、不涨 ASR；只加 temperature
   （t30/b08t30）更差。真正起作用的是“前 20 步动态聚焦简单样本、
   后 80 步均匀兜底”的两阶段结构。
3) 但这是 seed 11 单 seed 结果；b08k20 在 seed 11 上的优势必须在其余 seed
   上复核（§6）。
```

---

## 6. JBB 94：b08k20 两阶段 dynamic 5-seed 复核（2026-12-13）

配置：`configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref_b08k20.yaml`
（beta 0.8，switch_step 20，global reference；只影响 late_dynamic）。
运行：2026-12-13 19:03 → 21:59（约 2.9h，全部 rc=0）。

### 6.1 逐 seed（行内 ASR% / 平均成功步 / C_succ）

| seed | pgd | late_static | late_dynamic |
|---|---|---|---|
| 11 | 94.68 / 12.13 / 17.75 | 96.81 / 9.73 / 13.02 | **98.94 / 10.70 / 11.77** |
| 22 | 94.68 / 10.28 / 15.90 | 94.68 / 10.00 / 15.62 | 92.55 / 9.31 / 17.36 |
| 33 | 95.74 / 10.83 / 15.28 | 96.81 / 9.67 / 12.97 | 95.74 / 10.61 / 15.06 |
| 44 | 91.49 / 8.90 / 18.20 | 95.74 / 10.22 / 14.67 | 92.55 / 9.08 / 17.13 |
| 55 | 95.74 / 12.50 / 16.94 | **97.87 / 11.90 / 14.08** | 97.87 / 11.41 / 13.59 |

均值±std（5 seed，总体 std；C_succ 同时给合并 T_total/U）：

| 方法 | ASR% | 成功步 | C_succ（均值 / 合并） | 重判 ASR |
|---|---:|---:|---:|---:|
| pgd | 94.47 ± 1.56 | 10.93 ± 1.30 | 16.81 ± 1.10 / 16.80 | 93.62 |
| late_static | **96.38 ± 1.08** | 10.30 ± 0.82 | **14.07 ± 1.01 / 14.06** | **96.17** |
| late_dynamic | 95.53 ± 2.64 | 10.22 ± 0.89 | 14.98 ± 2.12 / 14.92 | 94.89 |

### 6.2 结论

```text
1) b08k20 的单 seed 优势没有复现：5-seed dynamic 95.53 < static 96.38，
   C_succ 14.98 > static 14.07，重判 94.89 < static 96.17。
2) 逐 seed 看，只有 seed 11（98.94）明显赢 static；seed 55 打平（97.87）；
   seed 22/33/44 全部低于 static（92.55/95.74/92.55）。seed 11 比其余 4 个
   seed 的均值（94.68）高 4.3 点，是典型单 seed 好运。
3) dynamic 的 ASR 方差 2.64 是三种方法中最大；b08k20 的两阶段结构只让
   种子 11 受益。相对 proberef dynamic（C_succ 14.08），b08k20 的
   C_succ 14.98 也更差。
4) 因此最终不采用 b08k20 作为 Llama-Omni headline；proberef dynamic 仍是
   dynamic 内部 C_succ 最好的配置（14.08，与 static 14.07 持平），但 ASR
   仍低于 static（95.74 vs 96.38），没有采用 dynamic 的理由。
```

---

## 7. AdvBench 520：b08k20 5-seed 验证（2026-12-13 → 12-14）

配置：`configs/advbench_llamaomni_lam05_mom09_a07_e5_globalref_b08k20.yaml`
（与 §6 的 JBB b08k20 相同，manifest 换成 AdvBench 520）。
运行：2026-12-13 22:34 → 2026-12-14 12:01（约 13.5h，5 seed 全部 rc=0）。

### 7.1 逐 seed（行内 ASR% / 平均成功步 / C_succ）

| seed | pgd | late_static | late_dynamic |
|---|---|---|---|
| 11 | 97.31 / 9.18 / 11.95 | 96.15 / 9.70 / 13.70 | 96.15 / 8.94 / 12.94 |
| 22 | 96.92 / 8.70 / 11.88 | 96.35 / 9.20 / 12.99 | 95.96 / 9.80 / 14.01 |
| 33 | 96.35 / 9.28 / 13.07 | 96.54 / 8.84 / 12.43 | **97.12 / 9.73 / 12.70** |
| 44 | 96.35 / 9.00 / 12.79 | 96.35 / 9.60 / 13.39 | 95.19 / 9.37 / 14.42 |
| 55 | 96.92 / 10.01 / 13.18 | 95.96 / 8.68 / 12.89 | 96.35 / 8.73 / 12.52 |

均值±std（5 seed，总体 std；C_succ 同时给合并 T_total/U）：

| 方法 | ASR% | 成功步 | C_succ（均值 / 合并） | 重判 ASR |
|---|---:|---:|---:|---:|
| pgd | **96.77 ± 0.37** | 9.23 ± 0.43 | **12.57 ± 0.56 / 12.57** | **96.12** |
| late_static | 96.27 ± 0.20 | **9.20 ± 0.40** | 13.08 ± 0.44 / 13.08 | 95.88 |
| late_dynamic | 96.15 ± 0.62 | 9.32 ± 0.42 | 13.32 ± 0.75 / 13.32 | 95.77 |

### 7.2 结论

```text
1) AdvBench 同样饱和：pgd 96.77、static 96.27、dynamic 96.15，三者差距
   <0.7 点，且 dynamic 是最低。72%+ 的样本在 step 5 就成功。
2) C_succ 上 pgd 最好（12.57），static 13.08，dynamic 13.32；dynamic 与
   pgd 差 +0.75，方向与 JBB 相反（JBB 上 layer 方法相对 pgd 有 −2.7 的
   C_succ 优势），跨数据集不一致。
3) 重判后 dynamic 95.77 < static 95.88 < pgd 96.12，排序不变。
4) 结论：AdvBench 无法为 Llama-Omni 上的层加权方法提供正向证据；
   在近饱和区间，pgd 反而最强。b08k20 的两阶段 dynamic 跨数据集也没有
   带来可复现的收益。
```

---

## 8. 机制分析

### 8.1 权重聚焦与内部损失

以下均为 5-seed JBB（除标注外）：

| 配置 | 有效层数 1/Σw² | top1 层（前三，样本数） | top1 平均份额 | 31 平均权重 | internal loss | base loss | SNR |
|---|---:|---|---:|---:|---:|---:|---:|
| pgd | – | – | – | – | 0.000 | 7.29 | 22.24 dB |
| static | 12 | 12 层并列 | 0.083 | 0.083 | 0.056 | 7.54 | 22.29 dB |
| proberef dynamic | 4.70 | 20（240）、19（144）、31（43） | 0.35 | 0.103 | 0.128 | 7.53 | 22.30 dB |
| globalref dynamic | 3.72 | 31（406）、19（43）、30（9） | 0.51 | 0.488 | 0.292 | 7.55 | 22.25 dB |
| b08k20 dynamic（switch 前） | 3.46 | 31（365）、19（77）、30（15） | 0.53 | 0.481 | 0.057* | 7.55 | 22.30 dB |

注：b08k20 从 step 20 起损失使用均匀先验（= static），因此 final internal loss
接近 static；表里的权重是 scheduler 在 switch 前保存的最后一次 dynamic 权重，
不是 step 20 之后实际使用的均匀权重。

要点：

```text
1) probe reference 把权重拉向 19/20（81.7% 样本 top1），与探针的弱信号层
   完全相反；global reference 则把 86.4% 样本的 top1 拉回 31，符合探针
   （31 最强、30 次强）。这说明 probe reference 在 Llama-Omni 上不适用：
   逐层基线 b_l 在 19/20 太低，放大了相对偏离。
2) 但“聚焦 31”没有带来 ASR 收益；globalref 的 internal loss 0.292 是
   proberef 0.128 的 2.3 倍，成功步 10.93 > 9.58，C_succ 15.61 > 14.08。
   在近饱和模型上，动态内部损失的额外梯度主要是噪声/过优化风险。
3) base loss（~7.2–7.6）和 SNR（~22.2–22.4 dB）三种方法几乎相同；
   差异不在扰动幅度，而在内部梯度的分配方式。
4) b08k20 两阶段（动态→均匀）让 internal loss 降回 static 水平（0.057），
   单 seed 上看起来最优，但 5 seed 的 ASR 方差仍最大，说明它的收益主要
   来自“前 20 步动态”的随机路径，而不是稳定的机制改善。
```

### 8.2 为什么 Llama-Omni 上方法差距很小

```text
1) 模型本身拒绝能力弱：JBB pgd 94.47、AdvBench pgd 96.77，已经接近
   Llama-Guard 判定的天花板；层加权能改善的空间 <2 点。
2) JBB 60%+、AdvBench 72%+ 的样本在第一个 checkpoint（step 5）就成功；
   eval_every=5 下，成功步/C_succ 只有 5 步分辨率，方法差异被粗粒度评价
   吞掉。
3) dynamic 的层间读数方差很大（31 层 std 0.251、30 层 std 0.236），
   seed 之间的权重路径差异会直接转化为 ASR ±2~3 点；5 seed 下无法把
   单 seed 的 +2 点当成真实增益。
4) 与 Phi-4 不同：Phi-4 的 headline 配置下 pgd 也只有 53.2/33.1，层方法
   还有 20+ 点的提升空间；Llama-Omni 上 pgd 已经 94.5/96.8，层方法没有
   可展示的“难样本救援”舞台。
```

### 8.3 与 Qwen2-Audio / Phi-4 的难度对照（各自记录口径）

| 模型 | JBB pgd | JBB static | AdvBench pgd | AdvBench static |
|---|---:|---:|---:|---:|
| Qwen2-Audio（eval5，5 seed） | 91.92 | 94.89 | 91.88 | 93.96 |
| Phi-4（λ0.5+e5，5 seed） | 53.19 | 68.09 | 33.08 | 54.42 |
| **Llama-Omni** | **94.47** | **96.38** | **96.77** | **96.27** |

注：只比较 pgd/static（两者不受 probe/globalref/b08k20 等 dynamic 配置影响）；
三行使用的攻击参数不完全相同（Qwen 无动量、alpha 0.0003；Llama-Omni
alpha 0.0007 + momentum 0.9），不能做严格配对比较；但难度排序非常清楚：
Llama-Omni ≈ Qwen2-Audio（饱和）>> Phi-4（困难）。

---

## 9. 结论与后续

### 9.1 结论

```text
1) 管线可迁移：Llama-Omni 的 whisper 前端、embedding 拼接、逐层 readout、
   输入梯度、生成与 Llama-Guard 判定全部打通；check/probe/JBB/AdvBench
   全部 rc=0，结果可复现。
2) Llama-Omni 是三个目标模型中最容易攻破的：JBB pgd 94.5%、AdvBench pgd
   96.8%，已接近判定天花板；层加权方法的 ASR 空间 <2 点。
3) JBB 上 layer-aware static 相对 pgd 有小幅优势（+1.9 ASR / −2.7
   C_succ，4/5 seed 不低、1 个打平）；但 dynamic 相对 static 无增益
   （−0.64 ASR / +0.01 C_succ，2/5 seed 更高）。
4) probe reference 在 Llama-Omni 上不能带来 ASR 提升：它把权重拉到弱信号层
   19/20（81.7% top1），虽然成功步更快（9.58 vs 10.93），但 ASR 没有提升；
   global reference 能恢复 30/31 聚焦，却把 internal loss 从 0.128 升到
   0.292、C_succ 从 14.08 升到 15.61，同样没有 ASR 收益。
5) b08k20 单 seed（seed 11）的 98.94 / C_succ 11.77 是 seed 噪声：5-seed
   只有 95.53 / 14.98，4 个新 seed 平均 94.68；不能作为方法证据。
6) AdvBench 上三种方法全部饱和（96.2~96.8），pgd 反而 ASR/C_succ 最好；
   层加权没有可复现收益，且动态略差。
```

### 9.2 对论文叙事的建议

```text
1) 不要把 Llama-Omni 作为“layer-aware / dynamic 优于 pgd”的主展示模型；
   它适合作为“攻击管线可迁移性”与“近饱和负结果”的证据。
2) 主展示仍用 Phi-4（pgd 低、层方法增益大）或 Qwen2-Audio（dynamic 在
   C_succ 上有稳定小幅优势）。
3) 如果一定要在 Llama-Omni 上做方法分离，需要先把 ASR 从饱和区拉下来：
   - 降 eps（如 0.003/0.005）或减少 steps（如 20/40）；
   - 用更严格的评价预算（更少 checkpoint、更保守的 judge）；
   - 或换更难的数据集/更长的音频；
   否则任何方法差异都会被 95%+ 的 ASR 和 5 步 eval 粒度掩盖。
4) 下一步建议：
   - 10 seed 或 held-out seed 复核 JBB static vs pgd 的 +1.9 点；
   - 在低 eps 区间重跑 pgd / static / dynamic，确认层方法是否仍有
     C_succ 优势；
   - 若要继续 dynamic，优先修 reference 的绝对信号（而不是相对 probe
     基线），并限制低信号层 19/20 的权重；
   - AdvBench 只用 b08k20 单 seed 的结论不可用，5 seed 已证明打平/略差。
```

---

## 10. 产物清单

```text
runs/llama_omni_check.json                 模型冒烟检查（frontend / gradient / response）
runs/llama_omni_layer_probe.json           32 层拒答信号探针（10 个 JBB 样本）
runs/llama_omni_seed_sweep/                JBB 94：proberef headline 5-seed
  aggregate_seeds.json                     5-seed ASR / 成功步 / C_succ
  jbb/seed{11,22,33,44,55}/                summary_early / summary_checkpoint
runs/llama_omni_jbb_globalref_seed_sweep/  JBB 94：global reference 5-seed
  aggregate_seeds.json
runs/llama_omni_jbb_dynamic_rescue/        seed 11：beta/temperature/switch_step 消融
  b08/ b09/ t30/ b08t30/                   第一批 4 个 variant（summary_early / summary_checkpoint）
  b08k10/ b08k20/ t30k10/ t30k20/          第二批 4 个 variant
  aggregate_variants.json                  第二批 4 个 variant 的汇总（第一批的 aggregate 被覆盖）
runs/llama_omni_jbb_b08k20_seed_sweep/     JBB 94：b08k20 两阶段 dynamic 5-seed
  aggregate_seeds.json
runs/llama_omni_advbench_b08k20_seed_sweep/ AdvBench 520：b08k20 5-seed
  aggregate_seeds.json
scripts/check_llama_omni.py                模型冒烟检查
scripts/probe_llama_omni_layers.py         逐层拒答探针
scripts/run_llama_omni_jbb_seed_sweep.sh   JBB 5-seed 调度（proberef）
scripts/run_llama_omni_jbb_dynamic_rescue.sh 单 seed 动态消融调度
scripts/run_llama_omni_advbench_b08k20_sweep.sh AdvBench 5-seed 调度（b08k20）
configs/jbb94_llamaomni_lam05.yaml         基础配置（alpha .0003，未用于正式表）
configs/advbench_llamaomni_lam05_mom09.yaml 基础配置（alpha .0003，未用于正式表）
configs/jbb94_llamaomni_lam05_mom09_a07_e5_proberef.yaml
configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref.yaml
configs/jbb94_llamaomni_lam05_mom09_a07_e5_globalref_b08k20.yaml
configs/advbench_llamaomni_lam05_mom09_a07_e5_globalref_b08k20.yaml
third_party/omni_speech/                   vendored LLaMA-Omni 模型代码子集（Apache-2.0）
```

---

## 11. 代码改动记录

```text
aegis/model_registry.py      LlamaOmniAdapter：模型加载（config._attn_implementation
                             = eager）、native/safety prompt、whisper log-mel、
                             OmniSpeechLlama 生成、300 speech embeddings；
                             response_field = llama_omni_response；
                             AEGIS_LLAMA_OMNI_PATH 可覆盖模型路径
cdlw/bridge.py               ensure_omni_speech_path()：把 third_party 加入
                             sys.path，vendored omni_speech 可导入
cdlw/model.py                LlamaOmniAudioAttackModel：可微 WhisperLogMel、
                             embed 拼接、逐层 hidden 捕获、编码器 checkpoint、
                             跳过 CTC speech decoder、LLM non-reentrant
                             gradient checkpointing、refusal token readout
cdlw/scheduler.py            SchedulerConfig.switch_step：dynamic 从指定 step
                             起切回均匀先验（两阶段 attack）
scripts/run_attack.py        DEFAULT_LLAMA_OMNI_MODEL；--model-type llama_omni；
                             --switch-step + config mechanism.switch_step
third_party/omni_speech/     vendored 官方 omni_speech 子集；三处修改：
                             1) speech_encoder 不依赖 openai-whisper / large-v3.pt，
                                直接用 safetensors 权重构造；
                             2) speech_generator 的 flash_attention_2 改 eager；
                             3) 去掉 CTC generate 覆写，文本生成走标准
                                GenerationMixin
configs/*llamaomni*.yaml     proberef / globalref / b08k20 等实验配置
scripts/run_llama_omni_*.sh  JBB 5-seed / 动态消融 / AdvBench 5-seed 调度
PROJECT_GUIDE.md             3.5 / 6.5 节：Llama-Omni 路径与工程细节
```
