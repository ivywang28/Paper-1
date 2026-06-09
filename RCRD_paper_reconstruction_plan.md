# RGB-D 少样本工业异常检测论文重构方案

## 0. 一句话结论

旧稿不能在原有 `edge-guided consistency + EdgeMAE + calibration` 主线上小修小补。审稿意见实际否定的是核心假设：RGB 边缘、Depth/3D 边缘并不天然一致，边缘显著性也不等价于异常显著性。因此新论文应重构为：

> 在少样本 RGB-D 工业异常检测中，分别建模 RGB appearance evidence 与 3D geometry evidence，并在区域条件下估计每类证据的可信度，再进行 residual-level fusion。

推荐新题目：

> Reliability-Calibrated Regional Evidence Fusion for Few-Shot RGB-D Industrial Anomaly Detection

可用方法名：

> RCRD-Net: Reliability-Calibrated Regional Distillation Network

## 1. Decision Letter 映射出的硬伤

审稿意见可归纳为 6 类，不是 20 多个孤立问题。

1. 核心假设不稳
   - Sobel edge 不足以代表 geometry-texture coupling。
   - 正常倒角、孔、边界、印刷、反光会天然造成 RGB 与 3D 不一致。
   - 强 consistency loss 可能把弱相关区域推向错误对齐。

2. Depth edge 作为先验风险高
   - MVTec 3D-AD 深度存在噪声、缺失、量化误差。
   - Sobel 会放大边界噪声和正常高曲率结构。

3. EdgeMAE 贡献不足且叙事脆弱
   - 保留 top-edge patches 容易偏向正常结构边界。
   - 原 ablation 中 EdgeMAE 增益小，fine-tuning 与 calibration 增益大。

4. 实验不足以支撑“工业部署”
   - 缺少 modality dropout、RGB-D shift、depth corruption、missing depth patch、真实噪声模型。
   - 声称 real-time 但未给 FPS、latency、FLOPs。
   - 只突出 Cable Gland/Rope 或 Cable Gland/Dowel，不足以覆盖不同几何-纹理类型。

5. 超参数与符号不可复现
   - `lambda/alpha/tau/masking ratio/K/sigma` 缺少原则。
   - 两处 lambda 混用。
   - 公式中的 `B/Np/p/sigma` 未清晰定义。

6. 论文组织问题
   - Introduction 太泛，related work 不聚焦。
   - 图注不足，缺少中间结果。
   - terminology 混用 geometry-texture / geometry-topology。

## 2. 新论文主线

### 2.1 核心问题

> How can few-shot RGB-D industrial anomaly detection learn trustworthy anomaly evidence when RGB and 3D cues are partially inconsistent, noisy, and region-dependent?

### 2.2 核心假设

新论文不再假设 RGB 与 3D 强一致，而是假设：

1. 正常性是区域依赖的：同一物体上孔、边缘、平面、纹理区域的正常分布不同。
2. 异常证据是模态依赖的：划痕/污渍偏 RGB，凹陷/凸起偏 3D，部分缺陷同时出现。
3. 证据可靠性应先于融合：当某一模态噪声大、缺失多、区域分配不稳或与另一模态冲突时，它的 residual 不应被等权使用。

### 2.3 新贡献写法

建议贡献点压缩为 3 个：

1. Region-conditioned normality modeling
   - 用 frozen DINOv2 patch tokens 在 few-shot normal references 上建立区域锚点。
   - RGB 与 3D residual 都在对应 region 内计算，避免 global memory 误匹配。

2. Geometry reliability-aware residual learning
   - 不再使用 depth Sobel edge 作为主先验。
   - 通过局部 3D token 的正常性残差与扰动稳定性估计几何证据可靠性。

3. Reliability-calibrated dual-evidence fusion
   - 融合对象是 `d_rgb` 与 `d_geo`，不是直接 feature concat，也不是强制 consistency。
   - 用 region confidence、modality reliability、residual disagreement 动态控制融合权重。

实验贡献可以作为第 4 个贡献：

4. Modality Conflict Evaluation Protocol
   - 系统评估 RGB corruption、Depth corruption、RGB-D spatial shift、modality-specific anomaly synthesis、normal-structure false positives。

## 3. 是否保留旧稿模块

| 旧模块 | 建议 | 原因 |
|---|---|---|
| Sobel-based G-T consistency | 删除主贡献，只作为失败 baseline | 被审稿人直接击中；强一致性假设不稳 |
| EdgeMAE | 不作为主线；最多作为 supplementary baseline | 增益小且容易关注正常边缘结构 |
| Input perturbation + temperature scaling | 改名为 reliability analysis，不作为主要性能来源 | 原稿被质疑 latency 与 calibration trick |
| ViT-Base RGB + Point Transformer depth | 简化 | backbone 不对称被质疑；few-shot 下重模型风险高 |
| Full fine-tuning | 禁止作为主结果 | 原 ablation 显示最大提升来自 tuning，容易否定核心贡献 |

## 4. 方法框架

### 4.1 输入与设定

- RGB: `[B, 3, H, W]`
- Depth or XYZ: `[B, 1/3, H, W]`
- ValidMask: `[B, 1, H, W]`
- Few-shot normal reference set: `K = 1, 2, 4, 8`
- 输出：
  - patch-level anomaly map
  - image-level anomaly score
  - reliability/alpha maps for interpretability

### 4.2 Module A: Frozen DINOv2 RGB tokenizer

可行性：高。

推荐实现：

- 使用 frozen `DINOv2 ViT-B/14` 或 `ViT-S/14`。
- 第一版用 448x448 输入，得到 32x32 patch tokens；224x224 的 16x16 token 对小缺陷偏粗。
- 不用 CLS token，只用 patch tokens。
- multi-layer 建议先用 `layers=[8, 10, 11]` 的 token concat + linear projection。
- 不做 full fine-tuning；最多训练一个很小的 projection/adapter，并在 ablation 中证明不是性能主因。

工程建议：

- 优先离线缓存 DINO features，否则 ablation 会很慢。
- 缓存键包含 category、shot seed、resolution、layer list、backbone name。

风险：

- DINO-only 可能已经很强。必须把 `region RGB prototype` 与 `DINO global memory` 作为强 baseline，否则新方法会被认为只是借 foundation model。

### 4.3 Module B: Normal-reference region anchoring

可行性：高，是最值得保留的核心模块。

MVP：

1. 提取 few-shot normal images 的 DINO patch tokens。
2. L2 normalize。
3. 对所有 reference patch tokens 做 K-means。
4. 测试 patch 分配到最近 anchor。
5. region confidence 用 nearest/second-nearest margin：

```text
RegConf(n) = sigmoid((d2(n) - d1(n)) / tau_region)
```

推荐默认：

- `K_region = 8/16/24` 做 ablation。
- distance 用 cosine distance。
- 如果某个 region patch 少于阈值，fallback 到 global memory。

不要一开始做：

- HDBSCAN
- ICM refinement
- per-image micro-region voting
- Mahalanobis assignment

这些可以作为后续增强，但不是 MVP。

### 4.4 Module C: Region-conditioned RGB residual

可行性：高。

定义：

```text
d_rgb(n) = min_m distance(F_rgb(n), P_rgb[Assign(n), m])
```

其中 `P_rgb[k]` 是第 k 个 region 的 normal prototype/memory bank。

推荐：

- 第一版保存每个 region 的全部 reference patch tokens。
- 如果显存或速度不够，再做 k-center greedy coreset。
- 所有 residual 先按 normal reference percentile 归一化：

```text
z_rgb(n) = (d_rgb(n) - q50_rgb[k]) / (q95_rgb[k] - q50_rgb[k] + eps)
```

优点：

- training-free。
- few-shot 下稳定。
- 容易解释。

风险：

- 如果 DINO patch tokens 已经足够强，3D 分支可能贡献不明显。需要 RGB-only anomaly synthesis 与 depth-only anomaly synthesis 来证明双证据必要性。

### 4.5 Module D: Region-conditioned 3D normality evidence

可行性：中等，是最大技术风险。

附件 3 中提出 teacher-student distillation 是合理方向，但直接在 1/2/4-shot 上训练 3D student 风险较高。建议分两层实现。

#### MVP 版本：region-conditioned geometry prototype

先不用复杂 teacher-student，使用 organized depth/XYZ patch 构建局部几何 token：

- local depth patch: `k x k`
- valid ratio
- normalized local depth
- optional normal map / xyz coordinates
- optional local plane residual、height variance、valid-mask pattern

用一个轻量 frozen/random-projection MLP 或 small CNN 投影为 `F_geo(n)`，然后像 RGB 一样做 region prototype residual：

```text
d_geo(n) = min_m distance(F_geo(n), P_geo[Assign(n), m])
```

这不是最终论文主贡献，但它是判断 3D 分支是否值得继续的最小验证。

#### Paper 版本：region-conditioned teacher-student distillation

如果 MVP 证明 3D evidence 有价值，再升级为：

```text
t_geo(n) = T_geo(X_geo(n), M_geo(n))
s_geo(n) = S_geo(X_geo(n), e_region)
L_geo = ||s_geo(n) - stopgrad(t_geo(n))||^2
d_geo(n) = ||s_geo(n) - t_geo(n)||^2
```

推荐 teacher 选择：

1. 首选：normalizing-flow teacher + MLP/CNN student，借鉴 AST 的非对称 teacher-student 思路。
2. 次选：EMA teacher，不推荐作为主论文，因为异常处 teacher/student 同构时差异可能不够。
3. 不推荐第一版上 Point Transformer，few-shot 和工程复杂度都不划算。

student conditioning 推荐：

- MVP: concatenate learnable region embedding。
- 进阶: FiLM conditioning。
- 不建议 separate head per region，few-shot 下容易让每个 head 样本更少。

判定标准：

- 如果 3D prototype 已经明显优于 handcrafted descriptor，可继续做 distillation。
- 如果 distillation 不如 prototype 或 handcrafted descriptor，应删除 distillation，主线改成 regional dual-prototype evidence fusion。

### 4.6 Module E: Geometric reliability

可行性：中等。

原始想法中 `m` 次扰动推理会被审稿人继续质疑 latency。因此建议分为训练/分析阶段与部署阶段。

训练/分析阶段：

```text
u_geo(n) = Var({T_geo(A_i(X_geo(n)))})
r_geo(n) = exp(-normalize(u_geo(n)))
```

扰动类型：

- small coordinate jitter
- valid-mask dropout
- local depth hole
- quantization
- boundary-preserving dropout

部署阶段：

- 默认 single-pass。
- 用一个 reliability head 预测 `r_geo`，训练目标来自扰动稳定性 pseudo-label。
- multi-pass reliability 只用于 robustness analysis，不作为实时主结果。

建议同时估计 RGB reliability：

```text
r_rgb(n) = density_confidence(F_rgb(n), P_rgb[k]) * RegConf(n)
```

否则融合会偏向“只校准 3D”，叙事不够对称。

### 4.7 Module F: Reliability-calibrated fusion

可行性：高，但必须保持简单。

推荐融合输入：

- `z_rgb(n)`: normalized RGB residual
- `z_geo(n)`: normalized geometry residual
- `r_rgb(n)`: RGB reliability
- `r_geo(n)`: geometry reliability
- `RegConf(n)`: region confidence
- `delta(n)=|z_rgb(n)-z_geo(n)|`

MVP 公式：

```text
w_rgb = r_rgb * RegConf
w_geo = r_geo * RegConf * sigmoid(-beta * delta)
s(n) = (w_rgb * z_rgb + w_geo * z_geo) / (w_rgb + w_geo + eps)
```

可选共识增强：

```text
s(n) = s(n) + gamma * min(z_rgb, z_geo) * I(r_rgb > tau_r and r_geo > tau_r)
```

建议第一版不要加共识增强，避免复杂。

阈值：

- `tau_rgb/tau_geo/tau_r` 用 normal reference percentile 设置。
- 所有超参数固定到类别共享，不按类别调参。
- 可以在 validation split 上只选择一次全局参数。

不要使用：

- 大 MLP fusion
- cross-modal Transformer fusion
- attention fusion 作为主方法

这些都容易被质疑学习到 positional bias 或成为黑箱。

## 5. Modality Conflict Evaluation Protocol

这是新论文能回应审稿人的关键。

### 5.1 标准 benchmark

主数据集：

- MVTec 3D-AD：主 RGB-D 工业异常检测 benchmark。
- Eyecandies：适合做 controlled RGB/depth/normal perturbation。

可选：

- Real-IAD D3：真实 2D/pseudo-3D/3D 场景，如果可获取可作为泛化实验。
- Real3D-AD：仅用于 3D branch，不作为 RGB-D fusion 主实验。

### 5.2 Few-shot split

建议主文：

- `1/2/4/8-shot normal references`
- 每个 shot 做 3 或 5 个 random seeds
- 所有类别都跑，MVP 可先跑 4 类

如果要和 CFM 对齐，可在 supplement 加 `5/10/50-shot`。

### 5.3 冲突与噪声协议

1. RGB corruption curve
   - color jitter, blur, specular highlight, stain-like texture, illumination shift
   - Depth 不变

2. Depth corruption curve
   - depth jitter, quantization, missing holes, valid-mask dropout, boundary noise
   - RGB 不变

3. RGB-D spatial shift
   - depth map shift: 1/2/4/8 pixels
   - 评估性能下降曲线是否平缓

4. Modality-specific anomaly synthesis
   - RGB-only anomaly: scratch/stain/color patch
   - 3D-only anomaly: dent/bump/local deformation
   - joint anomaly: RGB 与 3D 同区域变化

5. Normal-structure false positive subset
   - hole/chamfer/boundary/printed pattern/reflective area
   - 统计 normal samples 上这些区域的 mean score 与 top-k false-positive ratio

### 5.4 不破坏 GT 的原则

- 对真实异常样本，扰动尽量施加在 GT mask 外的正常区域，避免改变异常定义。
- 对正常样本合成 pseudo anomaly 时，必须保存 synthesis mask 作为 GT。
- 对 corruption robustness，只评估原 GT，不把 corruption 本身当异常，除非实验目标是 synthetic anomaly。
- 在线 perturbation 更适合 robustness curve；离线保存只用于论文可复现版本。

## 6. 消融实验重排

原附件 3 的消融太多。主文只保留最能证明逻辑链的 5 组。

### 6.1 必做主文消融

1. Region normality
   - global memory
   - fixed grid memory
   - K-means region memory
   - K-means + region confidence

2. Evidence branch
   - RGB-only
   - 3D-only
   - RGB+3D naive average
   - regional RGB + regional 3D

3. Fusion
   - naive average
   - concat MLP
   - attention fusion
   - proposed reliability fusion

4. Reliability
   - without reliability
   - manual reliability cue
   - perturbation reliability
   - single-pass reliability head

5. Robustness
   - RGB corruption curve
   - depth corruption curve
   - RGB-D shift curve
   - modality dropout

### 6.2 Supplementary

- DINO final layer vs intermediate layer vs multi-layer。
- `K_region = 4/8/16/24/32`。
- coreset size。
- geometry token type。
- shot seed sensitivity。
- latency/FLOPs/memory。
- EdgeMAE/Sobel G-T 作为旧主线 baseline。

## 7. 新论文结构

### Abstract

不要写“edge-aware / strong consistency / real-time without evidence”。建议写：

- RGB-D cues are often complementary but not consistently aligned.
- Few-shot normal references make feature fusion vulnerable to region mismatch and modality noise.
- Propose regional evidence modeling and reliability-calibrated residual fusion.
- Validate on standard few-shot benchmarks and modality conflict protocol.

### 1. Introduction

推荐 5 段：

1. 工业异常检测需要 RGB-D，但 few-shot normal references 是常态。
2. RGB 与 3D 的互补性并不等于一致性：正常区域中也会有 cue conflict。
3. 现有 fusion/consistency 方法的缺陷：global concat、direct alignment、fixed weighting、calibration-only。
4. 本文问题定义：region-dependent trustworthy evidence。
5. 贡献列表。

### 2. Related Work

只围绕 4 个点写：

1. RGB/3D/multimodal industrial anomaly detection。
2. Few-shot and memory-based anomaly detection。
3. Foundation features for dense anomaly evidence。
4. Reliability/uncertainty-aware multimodal fusion。

不要铺太广。

### 3. Method

1. Problem setup。
2. Frozen foundation tokenizer and regional anchors。
3. Region-conditioned RGB evidence。
4. Region-conditioned 3D evidence。
5. Reliability estimation。
6. Reliability-calibrated fusion。
7. Complexity and deployment mode。

### 4. Experiments

1. Datasets and few-shot protocol。
2. Baselines。
3. Metrics。
4. Implementation details and hyperparameter table。
5. Standard results。
6. Modality conflict results。
7. Ablation。
8. Qualitative analysis。
9. Runtime。

### 5. Discussion

单独列出：

- When RGB dominates。
- When 3D dominates。
- Failure cases。
- Limitations。
- Future work。

## 8. MVP 实现路线

### 8.1 先跑 4 个类别

建议：

- bagel：纹理/外观明显。
- cable_gland：边界与正常结构复杂。
- cookie：纹理缺陷。
- dowel 或 foam：几何变化更明显。

### 8.2 最小模块顺序

1. Dataset loader
   - 输入 RGB/depth/XYZ/valid mask/GT。
   - 支持 category、shot、seed。

2. Feature cache
   - DINO patch tokens。
   - geometry local tokens。

3. Region anchoring
   - K-means anchors。
   - Assign map + RegConf map。

4. RGB residual
   - region prototype memory。
   - `d_rgb` map。

5. 3D residual MVP
   - local geometry token。
   - region prototype residual。
   - `d_geo` map。

6. Reliability
   - `r_rgb = density confidence * RegConf`。
   - `r_geo = perturbation variance` 或 single-pass placeholder。

7. Fusion
   - fixed reliability formula。
   - output final score + alpha/weight maps。

8. Metrics + visualization
   - I-AUROC, P-AUROC, AUPRO, pixel AP, F1-max。
   - region map, `d_rgb`, `d_geo`, `r_rgb`, `r_geo`, fusion score。

### 8.3 建议代码结构

```text
project/
  configs/
    mvtec3d_rcrd_mvp.yaml
    ablation_region.yaml
    ablation_fusion.yaml
    robustness.yaml
  datasets/
    mvtec3d.py
    eyecandies.py
    transforms.py
    fewshot_split.py
  foundation/
    dinov2_extractor.py
    feature_cache.py
  regions/
    kmeans_anchor.py
    assignment.py
    confidence.py
  geometry/
    local_tokens.py
    prototype_geo.py
    distill_teacher.py
    distill_student.py
  prototypes/
    rgb_memory.py
    coreset.py
    residual.py
  reliability/
    perturbation.py
    density_confidence.py
    reliability_head.py
  fusion/
    reliability_fusion.py
    baselines.py
  experiments/
    train_distill.py
    build_memory.py
    evaluate.py
    evaluate_robustness.py
    visualize.py
  metrics/
    auroc.py
    aupro.py
    pixel_ap.py
    false_positive_regions.py
  utils/
    seed.py
    io.py
    logging.py
```

### 8.4 最小 YAML

```yaml
dataset:
  name: mvtec3d
  root: /path/to/mvtec3d
  categories: [bagel, cable_gland, cookie, dowel]
  shots: [1, 2, 4, 8]
  seeds: [0, 1, 2]
  image_size: 448

foundation:
  backbone: dinov2_vitb14
  layers: [8, 10, 11]
  freeze: true
  cache: true

region:
  method: kmeans
  k: 16
  distance: cosine
  confidence: margin
  fallback_min_patches: 20

rgb_residual:
  memory: all
  normalize: region_percentile
  q_low: 50
  q_high: 95

geometry:
  token: local_xyz_depth_valid
  patch_size: 7
  residual: region_prototype
  normalize: region_percentile

reliability:
  rgb: density_confidence
  geo: perturbation_variance
  perturbations: [jitter, mask_dropout, quantization]
  m: 4
  deploy_single_pass: true

fusion:
  method: fixed_reliability
  beta_delta: 1.0
  eps: 1.0e-6

metrics:
  image: [i_auroc]
  pixel: [p_auroc, aupro, pixel_ap, f1_max]
```

## 9. 风险排序与降级方案

| 风险 | 快速验证 | 失败后降级 |
|---|---|---|
| DINO-only 已接近 full proposed | 先跑 RGB global memory / RGB region memory | 论文转向“regional reliability benchmark”，削弱 3D claim |
| 3D distillation 不如简单几何 prototype | 4 类上比较 handcrafted / prototype / distill | 删除 distill，保留 regional 3D prototype |
| reliability fusion 不如 naive average | corruption/shift 下看下降曲线 | 改成 rule-based quality-aware weighting |
| 提升主要来自 post-hoc calibration | 对比 proposed w/o calibration vs calibration-only | 不把 temperature scaling 放主文贡献 |
| region clustering 不稳定 | 多 seed 测 RegConf 与 AUPRO 方差 | fixed grid + DINO similarity hybrid |
| latency 过高 | 统计 DINO cache / online inference / multi-pass 时间 | 主结果使用 single-pass reliability head |
| synthetic conflict 被质疑不真实 | Eyecandies + MVTec 3D + depth sensor style noise | 把 conflict protocol 定位为 diagnostic，不替代 benchmark |

## 10. Green-light / Red-flag 定量标准

### Green-light

建议继续推进的最低标准：

1. `region RGB residual` 相比 `global RGB memory`：
   - AUPRO 提升 >= 1.0 point，或 normal-structure FP 降低 >= 10%。

2. `3D regional residual` 相比 handcrafted descriptor：
   - 至少在 geometry-dominant 类别上 I-AUROC/P-AUROC 提升 >= 1.0 point。

3. `proposed fusion` 相比 naive average：
   - 标准 benchmark 平均提升 >= 0.5 point。
   - robustness AUC 提升 >= 2.0 points。

4. `proposed fusion` 相比 calibration-only：
   - 标准指标相当也可以，但 corruption/shift 下必须更稳。

5. `normal-structure FP subset`：
   - hole/chamfer/boundary 区域 top-k FP 降低 >= 15%。

### Red-flag

出现以下情况应调整论文主线：

1. DINO-only 与 full proposed 差距 < 0.2 point，且 robustness 无优势。
   - 改成 foundation-feature regional normality paper，不强行讲 RGB-D fusion。

2. 3D 分支在 depth-only anomaly synthesis 中无收益。
   - 删除 3D distillation，只保留 depth quality/reliability analysis。

3. reliability fusion 长期不如 naive average。
   - 不再使用 learned reliability，把论文转为 region-conditioned residual fusion。

4. 主要提升来自 calibration。
   - calibration 移到 appendix，主文只报告 uncalibrated 结果。

5. 模态冲突实验下 proposed 无优势。
   - 说明核心命题失败，应回到方法假设重新设计。

## 11. 直接回应审稿人的证据设计

| 审稿质疑 | 新设计如何回应 |
|---|---|
| Sobel edge 不足以代表所有缺陷 | 删除 Sobel 主先验，改为 region-conditioned evidence |
| 单视角缺陷可见性有限 | 明确 single-view 是设置限制，加入 limitation；不声称解决 view-dependent visibility |
| consistency loss 会导致 false positive | 不使用强 consistency loss；使用 residual disagreement 降权 |
| depth noise 被 Sobel 放大 | 不用 depth edge 主分支；depth corruption curve 评估 |
| lambda/alpha 手调 | 给统一 hyperparameter table 与全局固定策略 |
| EdgeMAE 增益小 | 不作为主贡献，只作为旧 baseline |
| Transformer 学 trivial correlation | residual-level fusion + region prototype，避免黑箱 cross-modal transformer |
| 计算成本不透明 | 必须报告 FPS、latency、FLOPs、memory，区分 cached/offline 与 online |
| RGB-D misalignment | shift curve 直接报告 1/2/4/8 pixel 性能下降 |
| modality dropout | 加 RGB dropout/depth dropout 实验 |
| 只展示少数类别 | 全 10 类主表，4 类只用于分析图 |
| 图注不清楚 | 每张图写“读者应该观察什么” |

## 12. 参考定位

新稿 related work 可以围绕以下论文组织：

- MVTec 3D-AD: RGB + high-resolution 3D industrial benchmark with anomaly-free training and annotated anomalous test samples.  
  https://arxiv.org/abs/2112.09045
- M3DM: multimodal RGB-3D memory/fusion baseline；其摘要明确指出 direct concat 会造成特征干扰，因此提出 hybrid fusion。  
  https://arxiv.org/abs/2303.00601
- CFM: crossmodal feature mapping，CVPR 2024 强 baseline，尤其需要比较 few-shot setting、速度和内存。  
  https://openaccess.thecvf.com/content/CVPR2024/html/Costanzino_Multimodal_Industrial_Anomaly_Detection_by_Crossmodal_Feature_Mapping_CVPR_2024_paper.html
- LSFA: local-to-global self-supervised feature adaptation，代表 2024 年强 3D/multimodal feature adaptation 思路。  
  https://arxiv.org/abs/2401.03145
- AST: asymmetric student-teacher，可作为 3D distillation 设计依据。  
  https://arxiv.org/abs/2210.07829
- PatchCore: memory bank + coreset，是 prototype/memory residual 的经典依据。  
  https://arxiv.org/abs/2106.08265
- DINOv2: frozen foundation features 的依据，但必须强调不 fine-tune。  
  https://arxiv.org/abs/2304.07193
- Eyecandies: controlled multimodal anomaly protocol 的合适数据集。  
  https://arxiv.org/abs/2210.04570

## 13. 最终建议

最稳的推进路线不是立即实现完整 RCRD-Net，而是按以下三步验证命题：

1. 先证明 region-conditioned RGB/3D residual 比 global memory 更可靠。
2. 再证明 reliability fusion 在 corruption/shift/modality-specific anomaly 下优于 naive fusion。
3. 最后再考虑是否加入 teacher-student distillation。如果 distillation 不能明显带来 geometry evidence 提升，应果断删掉。

换句话说，新论文的第一性目标不是“设计一个更复杂的融合网络”，而是证明：

> 在少样本 RGB-D 工业异常检测中，可靠性判断比强制跨模态一致性更重要。
