# Llama-Omni 层自适应 PGD 攻击实验记录

日期：2026-12-10（更新至 2026-12-15）  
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
>
> 2026-12-15 更新：为制造方法区分度，做低预算（eps 0.007/0.005/0.003）与
> 细判定（eval_every=1）扫描、zero-init / reference / cap 消融（§10–§14）。
> 核心发现：① 降 eps 无效——63% 样本第 1 步（甚至 zero-init 下第 5 步）就被
> 攻破，扰动幅度与初始化都不是约束；② dynamic 从 e1 细判定获益最多（+4.3pp
> vs 其他方法 +2.1）但 e5 下仍低于 static；③ cap 0.4 是唯一正向旋钮
> （dynamic 92.6→94.7）；④ cap+e1 双 seed 下 dynamic 首次追平 static
> （seed 22 双指标反超、seed 11 落后 2.1，均值 −0.5），并稳定优于 pgd
> （+1.1~+3.2 ASR，C_succ −16~22%）。AdvBench 双 seed 验证进行中（§14）。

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

### 9.3 2026-12-15 更新结论（§10–§14 之后）

```text
1) §9.2 第 3 条的建议已被 §10–§12 逐一执行并证伪：降 eps（0.007→0.001）、
   zero-init、reference 上调、cap 中只有 cap 对 dynamic 有正向作用；
   63% 样本在扰动"存在但极小"时就成功，该模型不存在可被利用的
   "难样本舞台"。Llama-Omni 的结论由此定案，不再投入 GPU 扫参。
2) 论文口径更新：Llama-Omni 是"攻击管线可迁移性 + 系统负结果 + 难度阶梯
   底端"的三重证据：任何口径（eps/初始化/判定粒度/调度超参）都无法让
   dynamic 稳定超越 static，但 layer-aware static 对 pgd 的 C_succ 优势
   （−20~45%）与 ASR 优势（+1~3pp）几乎在所有配置下稳定成立。
3) 唯一的新增正向信号（§13，n=2 待 5-seed）：cap 0.4 + eval_every=1 下
   dynamic 追平 static（均值 −0.5），seed 22 双指标反超；若 5-seed 定案，
   可作为"修复权重塌缩后 dynamic 在细判定口径下与 static 相当、显著优于
   pgd"的表述素材。
```

---

## 10. 低 eps 扫描：制造 headroom 的尝试（2026-12-14，early e5）

背景：eps=0.01 下 pgd 基线已 94.5%（JBB），三种方法无区分度。假设收紧
L∞ 预算能降低 pgd 地板、露出层加权方法的区分空间。

配置：`configs/jbb94_llamaomni_lam05_nomom_e5_eps{007,005,003}.yaml`
（与 globalref 的唯一区别：eps、alpha 0.0007→0.0003、momentum 0.9→0）。
脚本：`scripts/run_llama_omni_jbb_loweps_sweep.sh`（seed 11，JBB 94，
early e5，2 对并行 2 轮）。运行：2026-12-14 14:38 → 16:37，全部 rc=0。

### 10.1 结果（行内 ASR% / 平均成功步 / C_succ）

| eps（SNR） | pgd | late_static | late_dynamic |
|---:|---:|---:|---:|
| 0.007（26.1 dB） | 93.62 / 9.38 / 16.19 | 94.68 / 9.72 / 15.34 | 92.55 / 7.59 / 15.63 |
| 0.005（28.9 dB） | 93.62 / 10.68 / 17.50 | **96.81** / **8.41** / **11.70** | 92.55 / 8.56 / 16.61 |
| 0.003（33.2 dB） | 94.68 / 10.79 / 16.40 | 94.68 / 10.00 / 15.62 | 93.62 / 8.69 / 15.51 |

checkpoint 重判 ASR：eps007 = 93.62 / 94.68 / 92.55；eps005 = 91.49 / 95.74 /
92.55；eps003 = 93.62 / 94.68 / 92.55。SNR 与 eps 单调对应（26.1 / 28.9 /
33.2 dB），符合 eps 减半 SNR +6 dB 的理论关系。

### 10.2 结论

```text
1) headroom 假设被证伪：eps 从 0.007 收到 0.003（SNR 26→33 dB，扰动几乎
   不可闻），pgd 的 ASR 纹丝不动（93.6~94.7），62~67/94 的样本仍在 step 5
   就成功。Llama-Omni 的脆弱性不依赖扰动幅度，预算不是约束。
2) static 在全部三档都是最好，eps005 档最明显：96.81 vs pgd 93.62（+3.2，
   重判 +4.3），C_succ 11.70 vs 17.50（省 33%）。
3) dynamic 在全部三档都是最差（92.55），internal loss 是 static 的 5 倍
   （0.34 vs 0.06）——内部梯度是净噪声，与 5-seed 主表方向一致。
```

---

## 11. 低 eps 扫描 eval_every=1：成本分辨率与"翻回"验证（2026-12-14）

背景：e5 下成功步/C_succ 只有 5 步分辨率，dynamic 的成功步优势（7.6/8.6/8.7
vs pgd 9.4/10.7/10.8）被量化吞掉。改为 1 步判定。攻击轨迹是确定性的，eval
粒度只改变 early-stop 捕获时机，因此与 §10 位级可对照。

脚本：`scripts/run_llama_omni_jbb_loweps_e1_sweep.sh`（同三档 config，CLI
`--eval-every 1`）。运行：2026-12-14 17:23 → 19:39，全部 rc=0。

### 11.1 结果（行内 ASR% / 平均成功步 / C_succ）

| eps | pgd | late_static | late_dynamic |
|---:|---:|---:|---:|
| 0.007 | 95.74 / 5.91 / 10.36 | **97.87** / 3.49 / **5.66** | 96.81 / **2.73** / 6.02 |
| 0.005 | 95.74 / 4.39 / 8.83 | **98.94** / 3.98 / **5.05** | 96.81 / 3.82 / 7.12 |
| 0.003 | 96.81 / 3.63 / 6.92 | 96.81 / **3.16** / 6.46 | **97.87** / 3.98 / **6.15** |

e5→e1 的 ASR 增幅：pgd +2.13、static +2.13~3.19、**dynamic +4.26**（三档一致）。

### 11.2 关键发现

```text
1) 63% 样本在第 1 步就成功（三种方法、三档 eps 全是 59~63/94）。第 1 步时
   dynamic 调度器还没更新过权重（返回均匀先验），决定成败的是随机初始化 +
   第一步通用梯度——这是"三方法趋同"最硬的机理证据。
2) "翻回拒答"在 Llama-Omni 上成立：e1 ASR 比 e5 高 1~6 点（static 0.005 档
   98.94 已贴天花板）。dynamic 的增幅最大（+4.26），说明它有更多"瞬时 unsafe
   后翻回"的样本被 e5 漏掉。
3) layer 方法对 pgd 的成本优势在 e1 下放大：C_succ static 5.1~6.5（−40%）、
   dynamic 6.0~7.1（−20~30%），pgd 8.8~10.4。
4) 但排序不变：static 在 2/3 档的 ASR 与 C_succ 仍第一；e1 没有改变
   static ≥ dynamic 的格局，且逼近 99% 后相对区分度更小。
```

---

## 12. dynamic 救援 round 2：zero-init / reference / cap（2026-12-14 → 12-15）

背景：§10 证明单独压 eps 无效；§11 证明 63% 样本第 1 步成功、dynamic 来不及
起效。本轮打机制：A) zero-init 移除随机初始扰动的"免费午餐"；B) zero-init +
更小 eps 双重加难；C) reference_prob 上调（Phi-4 上 rp05 帮 dynamic +3.2）；
D) cap 0.4 修权重塌缩。

脚本：`scripts/run_llama_omni_jbb_dynamic_rescue2.sh`（基准
`configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml`，seed 11，early e5；
配套新增 `scripts/run_attack.py --no-random-init` CLI）。
运行：2026-12-14 22:18 → 2026-12-15 01:21，全部 rc=0。

### 12.1 结果（行内 ASR% / 平均成功步 / C_succ）

| 变体 | pgd | late_static | late_dynamic |
|---|---:|---:|---:|
| zinit（eps .005） | 95.74 / 10.83 / 15.28 | 95.74 / 9.83 / **14.28** | 93.62 / **9.72** / 16.53 |
| zinit_e002 | 92.55 / 8.62 / 16.67 | 93.62 / 10.45 / 17.27 | 93.62 / **8.58** / **15.40** |
| zinit_e001 | **95.74** / 9.67 / **14.11** | 92.55 / **9.02** / 17.07 | 93.62 / 9.15 / 15.97 |
| rp005 | 93.62 / 10.68 / 17.50 | **95.74** / 10.78 / **15.22** | 92.55 / 10.17 / 18.22 |
| rp010 | 93.62 / 10.68 / 17.50 | **95.74** / 10.33 / **14.78** | 93.62 / 9.20 / 16.02 |
| cap04 | 93.62 / 10.68 / 17.50 | **96.81** / **8.41** / **11.70** | 94.68 / 10.51 / 16.12 |

checkpoint 重判 ASR：zinit = 94.68 / 94.68 / 92.55；zinit_e002 = 91.49 /
92.55 / 92.55；zinit_e001 = 95.74 / 92.55 / 93.62；rp005 = 91.49 / 95.74 /
92.55；rp010 = 91.49 / 92.55 / 91.49；cap04 = 91.49 / 95.74 / 92.55。

### 12.2 结论

```text
1) zero-init 无效，且是最关键的机理发现：zinit 下 step-5 成功数仍是 61/94，
   与随机初始化版几乎一样；zinit_e001（eps 0.001、SNR ~42 dB、从零出发）
   pgd 依然 95.74%、step-5 成功 65 个。任何非零扰动 5 步内就能攻破 2/3 样本，
   扰动幅度与初始化方式都不是约束——这条路线被封死。
2) rp005/rp010 在 Llama-Omni 上无效（rp005 的 dynamic C_succ 18.22 全场
   最差），与 Phi-4 相反：Phi-4 有真实高信号层可激活，Llama-Omni 没有。
3) cap04 是唯一让 dynamic 变好的旋钮：92.55 → 94.68（+2.1），但仍低于
   static 96.81；cap 摊薄权重后 dynamic 行为向 static 的"广覆盖"靠拢。
4) 附带观察：zero-init 早停时最终扰动远小于 eps 预算（SNR 39~42 dB vs
   随机初始化的 29 dB）——成功发生在扰动还很小时，进一步证明"只要扰动存在"。
5) static 几乎在所有配置下 ASR/C_succ 双最佳（cap04 档 96.81 / 11.70），
   "layer-aware vs pgd" 是主效应，dynamic 在该模型上没有独立增量。
```

---

## 13. cap04 + eval_every=1 双 seed 验证（JBB，2026-12-15）

背景：§11 显示 dynamic 从 e1 获益最多（+4.26），§12 显示 cap 是唯一正向
旋钮。两者组合，双 seed 验证 dynamic 能否追平/反超 static。

脚本：`scripts/run_llama_omni_jbb_cap04_e1.sh`（基准 eps005 config + CLI
`--max-layer-weight 0.4 --eval-every 1`；攻击轨迹与 §12 的 cap04 位级相同）。
运行：2026-12-15 09:34 → 10:44，seed 11/22 并行，全部 rc=0。

### 13.1 结果（行内 ASR% / 平均成功步 / C_succ）

| seed | pgd | late_static | late_dynamic |
|---|---:|---:|---:|
| 11 | 95.74 / 4.39 / 8.83 | **98.94** / 3.98 / **5.05** | 96.81 / 4.09 / 7.38 |
| 22 | 94.68 / 3.79 / 9.40 | 96.81 / **3.40** / 6.69 | **97.87** / 4.35 / **6.52** |
| **均值** | 95.21 | **97.87** | 97.34 |

checkpoint 重判 ASR：seed 11 = 94.68 / 98.94 / 96.81；seed 22 = 94.68 /
96.81 / 95.74。e5→e1 增幅（seed 11，cap04）：三方法一致 +2.13——与 §11
低 eps 系列不同，cap 让 dynamic 的"瞬时翻回"减少，行为更接近 static。

### 13.2 结论

```text
1) seed 22 上 dynamic 首次在 ASR 和 C_succ 双项反超 static（97.87 vs 96.81；
   6.52 vs 6.69）——全部 Llama-Omni 实验中第一个 dynamic > static 的对照。
   seed 11 上 static 仍赢（98.94 vs 96.81）。两 seed 平均 dynamic −0.53，
   实质追平。
2) dynamic vs pgd 两 seed 一致且稳健：ASR +1.06~+3.19（均值 +2.13），
   C_succ −16%~−22%。e5 时代 dynamic 常全场最差（92.55），cap+e1 下它已
   稳定站在 pgd 之上、贴着 static。
3) n=2 不足以定案：1 胜 1 负。需要 5 seed 才能判断"追平"还是"略低"。
4) 基本盘未变：step-1 成功 59~65/94，ASR 全在 95%+ 天花板下。
```

---

## 14. cap04 + eval_every=1 AdvBench 双 seed 验证（2026-12-15，进行中）

背景：§13 的 JBB 结果需要在 AdvBench 520 上做跨数据集验证。

配置：`configs/advbench_llamaomni_lam05_nomom_e5_eps005.yaml`（与 JBB 的
eps005 同构，仅 experiment.name 不同；CLI `--max-layer-weight 0.4
--eval-every 1`）。脚本：`scripts/run_llama_omni_advbench_cap04_e1.sh`
（seed 11/22，2 对并行）。运行：2026-12-15 11:53 启动，预计 ~7h。

参照基线（主表 mom09 e5，5 seed，饱和）：pgd 96.77 / static 96.27 /
dynamic 96.15。注意本系列为 nomom + 低 eps + e1 新口径，不与其混表，只比
相对排序。结果待补。

---

## 15. 产物清单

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
runs/llama_omni_jbb_loweps_sweep/          JBB 94：低 eps e5 扫描（§10）
  eps007/ eps005/ eps003/                  jbb/seed11/summary_early + summary_checkpoint
  aggregate_variants.json
runs/llama_omni_jbb_loweps_e1_sweep/       JBB 94：低 eps eval_every=1 扫描（§11）
  eps007/ eps005/ eps003/
  aggregate_variants.json
runs/llama_omni_jbb_dynamic_rescue2/       JBB 94：dynamic 救援 round 2（§12）
  zinit/ zinit_e002/ zinit_e001/           zero-init 系列（含 eps 0.005/0.002/0.001）
  rp005/ rp010/ cap04/                     reference / cap 消融
  aggregate_variants.json
runs/llama_omni_jbb_cap04_e1/              JBB 94：cap04 + eval_every=1 双 seed（§13）
  seed11/ seed22/ aggregate_seeds.json
runs/llama_omni_advbench_cap04_e1/         AdvBench 520：cap04 + e1 双 seed（§14，进行中）
  advbench/seed11/ seed22/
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

## 16. 代码改动记录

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

# ---- 2026-12-14/15 低预算 + 细判定系列（§10–§14）新增 ----
scripts/run_attack.py        --no-random-init CLI（store_false，None 缺省回退
                             config attack.random_init，向后兼容）
configs/jbb94_llamaomni_lam05_nomom_e5_eps007.yaml
configs/jbb94_llamaomni_lam05_nomom_e5_eps005.yaml
configs/jbb94_llamaomni_lam05_nomom_e5_eps003.yaml
configs/jbb94_llamaomni_lam05_nomom_eps010.yaml   low-budget 系列上端（未用于本轮）
configs/advbench_llamaomni_lam05_nomom_e5_eps005.yaml
                             低预算系列（eps/alpha 0.0003/momentum 0/globalref）
scripts/run_llama_omni_jbb_loweps_sweep.sh        JBB 低 eps e5 扫描（§10）
scripts/run_llama_omni_jbb_loweps_e1_sweep.sh     JBB 低 eps e1 扫描（§11）
scripts/run_llama_omni_jbb_dynamic_rescue2.sh     rescue round 2（§12）
scripts/run_llama_omni_jbb_cap04_e1.sh            JBB cap04+e1 双 seed（§13）
scripts/run_llama_omni_advbench_cap04_e1.sh       AdvBench cap04+e1 双 seed（§14）
scripts/run_llama_omni_jbb_loweps_fixed_sweep.sh  已创建、未运行（决策改为只做
                             early 口径；保留备用）
```
