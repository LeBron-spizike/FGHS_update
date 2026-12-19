# KRGTS 项目进度文档

> **文档类型**：毕业论文第二个工作的研发进度记录
> **项目名称**：KRGTS-public（仓库名）/ KRGTS（模型类名）
> **基线项目**：FGHS — *Fine-Grained and Hierarchical Structure Learning for Few-Shot Molecular Property Prediction*（毕业论文第一个工作）
> **基线代码**：[https://github.com/LeBron-spizike/FGHS](https://github.com/LeBron-spizike/FGHS)
> **基线论文**：[`baseline/FGHS__Fine_Grained_and_Hierarchical_Structure_Learning_for_Few_Shot_Molecular_Property_Prediction.pdf`](baseline/)
> **运行环境**：conda 虚拟环境 `KRGTS`（Python 3.9.25 / torch 2.3.1+cu118 / PyG 2.6.1 / rdkit 2023.03.2，CUDA 可用）
> **最近更新**：2026-12-17

---

## 0. 摘要（TL;DR）

本项目在 FGHS（第一个工作）的基础上实现了**三视图分子表示 + 跨视图对齐 + 动态融合**的迭代升级，构成毕业论文的第二个工作。对比上游 FGHS 仓库，一共动了 **12 个文件**（功能性改写 6 个、注释/文档补全 5 个、README 待更新 1 个；另有 8 个文件与基线**完全一致**，未作改动）。其中**新功能**集中在 3 个文件（`models/model.py`、`meta_learner.py`、`dataset/dataset.py`），另外有 3 处 Bug 修复：

| 核心改动 | 文件 | 性质 |
|---|---|---|
| SMILES 序列视图编码器 | `models/model.py` + `dataset/dataset.py` | **新功能** |
| 跨视图投影对齐损失 | `models/model.py` + `meta_learner.py` | **新功能** |
| 动态三视图门控融合 | `models/model.py` | **新功能** |
| GIN 双重嵌入修复（**实测确认：原代码中原子类型/手性特征全部失效**） | `models/base_encoder.py` | **Bug 修复（重要）** |
| 二阶梯度与融合 SDPA 算子不兼容修复（**原代码在 `loss.backward()` 处必崩**） | `models/model.py` | **Bug 修复（阻断性）** |
| 任务 ID 张量索引修复 | `meta_learner.py` | **Bug 修复** |
| PCBA / ToxCast 数据集扩展 | `dataset/dataset.py` + `data/` | **新功能** |
| 三视图融合权重分布实验 | `experiments/fusion_analysis/`（新建） | **新实验** |

当前状态：**代码已实现并通过端到端冒烟测试**（原始代码有 2 处阻断性缺陷，本次已定位并修复，详见 §2.1(f) 与 §3.5）；
**三视图融合权重分布实验（10-shot + 1-shot）已全部完成**（均为单 seed，§6 / §6.15）；
**正式主实验（T6）已手动停止**：tox21 1-shot / 10-shot 有结果，sider 1-shot 中途停止，sider 10-shot 与 MUV 两项未跑；**基线 E0/E0b 与消融 E1–E8 尚未开始**，多 seed 训练未做，README 未更新。

### 🔴 头号发现：动态融合在长训练下**饱和坍塌**（§6.12）

融合权重分布实验给出的最重要结论 —— **它同时是正面证据和一个必须解决的问题**：

| 数据集 | 训练长度 | 平均 $\alpha$（结构/元素/序列） | $H(\bar\alpha)$（上限 1.099） | 逐分子熵 均±std | argmax 主导的分子占比 |
|---|---|---|---:|---:|---|
| Tox21 | **200 ep** | **0.191 / 0.530 / 0.279** | **1.009** | **0.952 ± 0.222** | 0.013 / 0.958 / 0.029 |
| Tox21 | **1000 ep** | 0.000 / 1.000 / 0.000 | 0.0001 | 0.0001 ± 0.0013 | 0.000 / 1.000 / 0.000 |
| SIDER | 200 ep（对照） | 0.031 / 0.933 / 0.036 | 0.291 | 0.212 ± 0.197 | 0.001 / 0.986 / 0.013 |
| SIDER | **1000 ep** | 0.000 / 0.997 / 0.003 | 0.0231 | 0.0009 ± 0.0194 | 0.000 / 0.996 / 0.004 |
| MUV | 200 ep（对照） | 0.000 / 0.000 / 1.000 | 0.0001 | 0.0000 ± 0.0015 | 0.000 / 0.000 / 1.000 |
| MUV | **1000 ep** | 0.000 / 0.000 / 1.000 | 0.0000 | 0.0000 ± 0.0000 | 0.000 / 0.000 / 1.000 |

> 口径说明：**平均 $\alpha$** 是所有分子上的权重均值；**argmax 主导的分子占比**是"哪个视图权重最大"的分子比例。
> 两者刻意并列 —— Tox21 ep200 平均 $\alpha$ 是 0.19/0.53/0.28（很均衡），但仍有 95.8% 的分子由元素视图取得最大权重，
> 说明"融合是动态的"与"多数分子偏好同一视图"**并不矛盾**，两者都需要报告。
>
> ⚠️ **MUV 是唯一的例外**：ep200 时就已经完全坍塌到序列视图（α=1.000），
> 也就是说 **MUV 从未出现过动态融合**，它不是"训练后才坍塌"，而是"一开始就赢者通吃"。
> 这个数据集依赖性是本实验最重要的发现之一（§6.12）。

- **早期（Tox21 ep200）动态融合真实存在**：三视图权重都在用（平均 0.19 / 0.53 / 0.28），
  逐分子熵的**标准差高达 0.222** —— 权重在分子之间大幅变化，
  这是创新点 I3 的直接证据；
- **但长训练下会坍塌**：softmax 饱和（99.3% 的样本 `max(α)=1.0`）→ 未选中的视图
  梯度锁死 → 不可逆的 winner-take-all，最终 α 退化成**常数**（std ~1e-6）；
- **三个数据集全都会坍塌，但胜出的视图不同**：Tox21 / SIDER → **元素视图**，
  MUV → **序列视图**。坍塌是系统性的，而胜出视图的数据集依赖性恰恰说明：
  如果不坍塌，本来确实会有值得学到的数据集级差异 —— 这给"如何防止坍塌"
  提供了明确动机；
- **单视图消融证明：门控"选对了视图"，但"锁死"是有代价的**（§6.13）。
  把门控强制成 one-hot 后对比 meta-test AUROC：门控选中的赢家视图确实就是
  当时单用性能最好的那个视图（Tox21/SIDER → 元素，MUV → 序列）；
  但从 ep200 到 ep1000，三个数据集的 AUROC **全部下降**
  （Tox21 0.835→0.825、SIDER 0.833→0.804、MUV 0.595→0.528），
  且 SIDER 上"结构视图单独用"（0.831）反而**高于**坍塌后的 native（0.804）。
  ⇒ 问题的本质是"**过度自信 + 不可逆**"，不是"选错视图"。
- **数据集难度差异解释了"赢家视图为何不同"**（§6.14）：
  MUV 每个 target 只有 **24–30 个正样本**（正样本率 0.16%–0.21%），
  10-shot 的 support 一次就吃掉其中 **1/3** ⇒ 任务近乎不可学，loss 在 ep200 后
  进入平台期、最终 AUC≈随机（0.53）；SIDER/Tox21 正负比例正常，
  元素视图（元素/官能团级粗粒度语义）先跑赢 ⇒ 坍塌到元素视图。
- **附带发现**：上游 FGHS 的 `models/base_encoder.py:409` 在 `forward` 内部新建
  `fusion_layer`，导致图编码器输出**每次前向都随机重投影**（实测 eval 模式同一输入
  两次前向差异 28%，且该层**从未被优化器更新**）。

结论：论文里应当**同时报告早期与终态两组分布 + 坍塌轨迹图**，并把"softmax 门控饱和"
作为一个有诊断、有曲线、可给解法的独立贡献点，而不是回避它。

---

## 1. 项目定位

### 1.1 基线：FGHS（毕业论文第一个工作）

FGHS 面向少样本分子性质预测（FSMPP），核心贡献是「**细粒度表示学习 + 层级结构学习**」：

**（1）细粒度表示学习（Fine-Grained, FG）**
- 原子级：引入手性（chirality）、芳香性（aromaticity）、键型（bond type）、键方向（bond direction）等化学描述符，增强原子节点初始特征；
- 键级：引入键型索引与方向索引，增强边特征；
- 经共享 GIN 编码器得到结构视图表示 `h_str`。

**（2）层级结构表示学习（Hierarchical Structure, HS）**
- 构建「原子—元素—官能团」三层语义图（元素视图 `G^ele`），把先验化学知识（元素 ↔ 官能团归属关系）注入分子表示，得到 `h_ele`。

**（3）双视图拼接融合**
- `h_fuse = MLP_fuse([h_str ‖ h_ele])`，池化得到分子级表示 `z_g`。

**（4）多关系图 + 任务感知关系推理**
- 构建分子-性质多关系图 MPRG：分子节点 + 性质节点，边类型包括
  - 分子-性质标签边（由 support 标签确定，带 active/inactive 指示）；
  - 分子-分子 **scaffold 指纹相似边** `S_ca`（2214 维指纹，Tanimoto 式）；
  - 分子-分子 **官能团相似边** `S_go`（49 维官能团向量）。
- 用 HMRGNN 做任务感知关系推理，得到任务级表示 `z_tau`。

**（5）情节式元学习 + 对比学习驱动的任务采样**
- 任务级对比损失 `L_ctr`（NT-Xent，温度 0.08）约束同一任务两个视图一致；
- 元任务采样器（`TaskSelector_graph`，策略梯度）；
- 辅助任务采样器（`Auxiliary_Selector`，以 query 分类性能为 reward 的策略梯度）。

**基线实验结果（论文 Table 3，ROC-AUC %）**

| Method | Tox21 1-shot | Tox21 10-shot | SIDER 1-shot | SIDER 10-shot | MUV 1-shot | MUV 10-shot |
|---|---:|---:|---:|---:|---:|---:|
| MAML | 75.74(0.48) | 80.21(0.24) | 67.81(1.12) | 70.43(0.76) | 60.51(3.12) | 63.90(2.28) |
| EGNN | 79.44(0.22) | 81.21(0.16) | 70.79(0.95) | 72.87(0.73) | 62.18(1.76) | 65.20(2.08) |
| IterRefLSTM | 80.97(0.10) | 81.10(0.17) | 71.73(0.14) | 69.63(0.31) | 48.54(1.12) | 49.56(5.12) |
| PAR | 80.46(0.13) | 82.06(0.12) | 71.87(0.48) | 74.68(0.31) | 64.12(1.18) | 66.48(2.12) |
| GS-Meta | 84.32(0.89) | 85.85(0.26) | 82.84(0.67) | 83.72(0.64) | 64.70(2.88) | 67.11(1.95) |
| HSL-RG | 79.65(0.22) | 80.95(0.26) | 71.77(0.79) | 74.66(0.52) | 67.22(1.56) | 70.38(1.35) |
| ADKF-IFT | 77.94(0.91) | 82.42(0.60) | 58.69(1.44) | 67.72(1.21) | 67.04(4.86) | 98.18(3.05) |
| KRGTS *(论文内基线)* | 86.49(0.18) | 87.19(0.11) | 84.74(0.20) | 84.83(0.15) | 68.93(0.65) | 72.63(1.99) |
| **FGHS** | **87.63(0.36)** | **87.66(0.33)** | **86.06(0.31)** | **86.74(0.34)** | **77.07(2.97)** | **82.18(1.95)** |

> ⚠️ **命名冲突提示**：FGHS 论文中「KRGTS」是作者用于做消融的**对比基线**（= 去掉 HS 与 FG 的纯关系图方法），并非 FGHS 本身。本项目沿用 `KRGTS` 作为新模型名，会与论文表格里的 KRGTS 行混淆。**建议在论文与代码中改名**（如 `FGHS-MV` / `KRGTS+` / `TriVG`），见 §9 待办 T1。

**基线消融（论文 Table 4，ROC-AUC %）**

| Method | Tox21 1-shot | Tox21 10-shot | SIDER 1-shot | SIDER 10-shot | MUV 1-shot | MUV 10-shot |
|---|---:|---:|---:|---:|---:|---:|
| w/o HS | 87.10(0.43) | 86.70(0.33) | 85.89(0.26) | 86.02(0.38) | 73.55(3.94) | 74.06(3.41) |
| w/o FG | 86.69(0.51) | 87.40(0.53) | 84.94(0.97) | 83.90(0.70) | 73.07(0.39) | 78.01(0.83) |
| w/o HS & FG | 86.49(0.18) | 87.19(0.11) | 84.74(0.20) | 84.83(0.15) | 68.93(0.65) | 72.63(1.99) |

### 1.2 本项目：KRGTS（毕业论文第二个工作）

FGHS 论文 **Conclusions（第 14 页）** 明确写下的两条 Future Work，正是本项目的立项动机：

> ① "the current view fusion strategy relies on **simple concatenation**, which limits dynamic adaptation across tasks."
> ② "Future work may incorporate **large-model-driven high-level semantic representations** — such as molecular description generation and chemical language models — to enhance deep chemical understanding. Moreover, exploring **learnable, task-aware view fusion mechanisms** could enable dynamic semantic alignment across datasets and tasks, further improving representation capacity and generalization performance."

本项目把这两点具体化为三个创新点：

| 编号 | 创新点 | 对应 FGHS 未来工作 | 核心代码 |
|---|---|---|---|
| **I1** | **序列视图（SMILES Sequence View）** | ① 高层语义表示 | `models/model.py:50-119`、`dataset/dataset.py:23-65` |
| **I2** | **跨视图对齐（Cross-View Alignment）** | ② 动态语义对齐 | `models/model.py:317-350`、`meta_learner.py:152-163` |
| **I3** | **动态融合（Dynamic Tri-View Fusion）** | ② 可学习 / 任务感知融合 | `models/model.py:121-156` |

### 1.3 总体架构对比

```
                      ┌───────────────────────────────────────────────┐
                      │            FGHS（第一个工作）                │
                      │                                               │
  SMILES ──RDKit──► 原子-键图 ──GIN(fine-grained)──► h_str ─┐       │
                      │                                      ├─concat─►h_fuse─pool─►z_g
                      └──ELEMENT_KG──► 元素/官能团层级图 ──GIN──► h_ele─┘       │
                                                                            │
                      z_g + 任务节点 ──MPRG(scaffold+group相似度)──► HMRGNN ──► z_tau
                                                                            │
                                        MAML 内循环 + NCE 对比 + 任务/辅助任务采样
                      └───────────────────────────────────────────────┘

                      ┌───────────────────────────────────────────────────────────────┐
                      │             KRGTS（本项目 / 第二个工作）                        │
                      │                                                               │
  SMILES ──RDKit──► 原子-键图 ──GIN(fine-grained)──► h_str ─┐                        │
                      │            ┌──────────────► z_struct                        │
                      └──ELEMENT_KG──► 元素/官能团层级图 ──GIN──► h_ele ─► z_element ─┤
                      │                                               │               │
  SMILES ──tokenizer─► token emb + pos emb ──Transformer×L──► z_seq ─────────────────┤
                      │                                               │               │
                      │                     ┌─────────────────────────┘               │
                      │                     ▼                                         │
                      │        ① 跨视图对齐: 投影头 + 余弦相似度                        │
                      │           L_align = (w_e·L_se + w_s·L_ss) / (w_e + w_s)        │
                      │                     │                                         │
                      │                     ▼                                         │
                      │        ② 动态融合: gate MLP → α (3 维 softmax, 逐样本)          │
                      │           z = α₁·z_struct + α₂·z_element + α₃·z_seq             │
                      │                     │                                         │
                      └─────────────────────┼─────────────────────────────────────────┘
                                            ▼
                          z_g + 任务节点 ──MPRG──► HMRGNN ──► z_tau ──► 分类头
                                            ▲
                          MAML 内循环（inner_loss = cls + λ_align · L_align）
```

---

## 2. 三大创新点详述

### 2.1 创新点 I1 —— 序列视图（SMILES Sequence View）

#### 动机
FGHS 的两个视图（细粒度结构图 + 层级元素图）都是**图拓扑**视图，只描述"原子怎么连"，不表达"这个分子在化学语言层面是什么"。SMILES 字符串序列则承载了另一类信息：官能团的**书写顺序/邻接模式**、整体的**拓扑轮廓**与子串级模式。图视图与序列视图是**互补**的。

#### 实现

**（a）分词与词表** — `dataset/dataset.py:23-41`
- 手工构建 55 条目的 `SMILES_VOCAB`（`<pad>`=0，`<unk>`=1，原子符号、芳香符号、键符号、环闭合数字、括号、双原子符号 `Cl`/`Br`、常见金属元素等）；
- 注意：`Cl` / `Br` 被作为**双字符 token** 优先切分，避免被误切成 `C` + `l`。

**（b）定长编码** — `dataset/dataset.py:43-65`
- `tokenize_smiles(smiles, max_len=128)` → `(input_ids, attention_mask)`；
- 超长截断、短则右 padding（`attention_mask=0`），padding_idx=0。

**（c）挂载到图数据** — `dataset/dataset.py:181-185`
- 每个 PyG `Data` 对象新增 `seq_input_ids` / `seq_attention_mask`（形状 `[1, 128]`）；
- 随 `collate` 一起被 PyG `Batch` 批处理（注意 PyG 会把 `[B, L]` 压平为 `[B*L]`，代码中做了 `view(-1, max_len)` 还原）。

**（d）序列编码器** — `models/model.py:50-119`
- `SMILESTransformerEncoder`：
  - token embedding + 可学习位置 embedding；
  - N 层 `StableTransformerBlock`；
  - **masked mean pooling**（按 `attention_mask` 加权求均值）；
  - 两层 MLP 投影到 `emb_dim=300`，与结构/元素视图**同空间**（为后续对齐与融合做准备）。

**（e）StableTransformerBlock** — `models/model.py:12-46`
- 手写 `nn.MultiheadAttention` + `LayerNorm`（post-norm）+ GELU FFN，**不直接使用 `nn.TransformerEncoderLayer`**；
- 原因：注释明确写 "stable Transformer block, avoid `torch._transformer_encoder_layer_fwd`"——规避该内部算子在特定 torch 版本 / 批尺寸下的行为不稳定问题；
- 使用 `key_padding_mask` 屏蔽 padding token 的注意力。

**（f）🔴 二阶梯度兼容性修复（`need_weights=True`）** — `models/model.py:34-46`

原始实现虽然绕开了 `nn.TransformerEncoderLayer`，但 `nn.MultiheadAttention` 内部仍会走 **融合 SDPA 算子** `_scaled_dot_product_efficient_attention`（CUDA 上自动选择）。该算子的 **backward 没有实现 double-backward**，而 MAML 的二阶元梯度（`--second_order 1` → `torch.autograd.grad(..., create_graph=True)`）**必须**要 double-backward。

因此原始代码在第一次 `loss.backward()` 时**直接崩溃**：

```
File "meta_learner.py", line 348, in train_step
    loss.backward()
RuntimeError: derivative for aten::_scaled_dot_product_efficient_attention_backward is not implemented
```

**修复**（一行）：把 `need_weights=False` 改为 `need_weights=True`。
`nn.MultiheadAttention` 在 `need_weights=True` 时走**显式数学实现**（`baddbmm` + `softmax`），该路径完全支持 double-backward。

**已实测验证**（torch 2.3.1+cu118，CUDA）：

| 配置 | double-backward |
|---|---|
| `need_weights=False`（原始） | ❌ `RuntimeError: derivative for aten::_scaled_dot_product_efficient_attention_backward is not implemented` |
| `need_weights=True`（修复后） | ✅ 通过 |

> 说明：`need_weights=True` 会额外返回注意力权重矩阵（代码中以 `_` 丢弃），并物化 `[B·heads, L, L]` 的注意力矩阵 —— 在 `L=128`、batch ≤ 数百的规模下显存开销可接受（约 26–42 MB）。
> 备选方案：全局关闭融合核 `torch.backends.cuda.enable_mem_efficient_sdp(False)` / `enable_flash_sdp(False)`，但影响面更大，不如局部修复干净。
>
> ⚠️ 若未来关闭 `--second_order`（改用一阶 MAML），该错误不会出现 —— **这正是它容易被漏掉的原因**：一阶下能跑通，二阶下才炸。

#### 涉及文件与超参数

| 文件 | 位置 | 内容 |
|---|---|---|
| `dataset/dataset.py` | `L23-41` | `SMILES_VOCAB` 词表 |
| `dataset/dataset.py` | `L43-65` | `tokenize_smiles()` |
| `dataset/dataset.py` | `L181-185` | 写入 `Data.seq_input_ids` / `seq_attention_mask` |
| `models/model.py` | `L12-46` | `StableTransformerBlock`（含 double-backward 修复） |
| `models/model.py` | `L50-119` | `SMILESTransformerEncoder` |
| `models/model.py` | `L196-206` | 模型内实例化 `self.seq_encoder` |
| `args_parser.py` | `L95-113` | `--use_seq_view` 等 8 个超参 |

---

### 2.2 创新点 I2 —— 跨视图对齐（Cross-View Alignment）

#### 动机
三个视图各自独立训练时，可能落在互不相干表示空间里（结构视图偏几何、元素视图偏先验知识、序列视图偏字面模式）。若不约束，动态融合时的加权组合就变成了**语义不匹配向量的加权平均**，反而引入噪声。需要一个显式的机制把三个视图拉到公共空间。

#### 实现

**（a）投影头** — `models/model.py:217-234`
- 三个独立 MLP 投影头：`struct_proj` / `element_proj` / `seq_proj`（`emb_dim → view_proj_dim → view_proj_dim`）。

**（b）对齐损失** — `models/model.py:317-350`
- **以结构视图为锚（anchor）**，元素视图与序列视图向结构视图对齐：
  ```
  p_s = normalize(struct_proj(z_struct))
  p_e = normalize(element_proj(z_element))
  p_q = normalize(seq_proj(z_seq))

  L_se = 1 - mean( cos(p_s, p_e) )      # 结构 ↔ 元素
  L_ss = 1 - mean( cos(p_s, p_q) )      # 结构 ↔ 序列

  L_align = (w_e·L_se + w_s·L_ss) / (w_e + w_s)
  ```
- 采用**余弦相似度**而非 L2 距离：只约束方向不约束范数，避免某个视图的幅值主导融合结果。

**（c）损失注入位置** — `meta_learner.py`
- 新增 `add_view_align_loss(loss, align_loss)`（`L152-163`）：`loss = loss + view_align_w * align_loss`；
- **注入点 1 —— MAML 内循环**（`meta_learner.py:230-234`）：`inner_loss = cls_loss + λ·L_align`；
- **注入点 2 —— 外层元损失**（`meta_learner.py:268-272`）：`eval_loss = cls_loss + λ·L_align`；
- **注入点 3 —— 测试期适配**（`meta_learner.py:463-467`）：保持与训练一致的优化目标。

**（d）关键设计决策：reward 不含对齐项**
`meta_learner.py:239-242` 与 `L274-276` 有明确注释：
> "Reward is still based on pure query classification loss. This avoids the auxiliary/task sampler being biased by the auxiliary regularization term."

即：**奖励信号只用纯 query 分类损失**，而对齐正则只作用于梯度更新。这样元任务采样器与辅助任务采样器不会去偏好"对齐项容易下降"的 task，采样器的分布不被正则项污染。这是一个**有意为之**的解耦设计。

**（e）返回签名扩展**
- `models/model.py:353` `encode_mol(data, return_align_loss=False)` —— 保留原签名兼容性；
- `models/model.py:462-464` `data_prepare` 计算 `align_loss = (s_align_loss + q_align_loss) / 2`（support 与 query 各算一次后取均值）；
- `models/model.py:519` `data_prepare` 返回值由 5 元组扩为 **6 元组**（新增 `align_loss`）；
- `models/model.py:528-535` `get_embedding` 同步解包；
- `models/model.py:538-560` `forward` 返回值由 5 元组扩为 **6 元组**：`support_logit, query_logit, tgt_s_y, tgt_q_y, graph_emb, align_loss`；
- `meta_learner.py` 中所有 `model(...)` 调用点（L199、L222、L260、L455、L506）同步解包 6 个返回值。

#### 涉及文件与超参数

| 文件 | 位置 | 内容 |
|---|---|---|
| `models/model.py` | `L217-234` | 三个投影头 |
| `models/model.py` | `L317-350` | `multi_view_alignment_loss()` |
| `models/model.py` | `L353-442` | `encode_mol` 返回对齐损失 |
| `models/model.py` | `L444-519` | `data_prepare` 聚合 support/query 对齐损失 |
| `meta_learner.py` | `L152-163` | `add_view_align_loss()` |
| `meta_learner.py` | `L230-234, L268-272, L463-467` | 三处损失注入点 |
| `args_parser.py` | `L115-129` | `--use_view_align` 等 5 个超参 |

---

### 2.3 创新点 I3 —— 动态融合（Dynamic Tri-View Fusion）

#### 动机
FGHS 用**固定拼接**融合两个视图（`h_fuse = MLP([h_str ‖ h_ele])`），隐含假设是"结构视图与元素视图同等重要且静态互补"。但：
- 不同分子上，两种视图的**信息量差异很大**（例如无机小分子元素视图几乎无信息，而大分子多环结构结构视图冗余）；
- 不同**任务**（毒性 / 副作用 / 虚拟筛选）依赖的视图也不同；
- 序列视图加入后，"三等分拼接"更不合理。

#### 实现

**TriViewFusion** — `models/model.py:121-156`
```python
z_cat = torch.cat([z_struct, z_element, z_seq], dim=-1)   # [B, 3D]
alpha = torch.softmax(self.gate(z_cat), dim=-1)            # [B, 3]  ← 逐样本门控
z = alpha[:,0:1]*z_struct + alpha[:,1:2]*z_element + alpha[:,2:3]*z_seq
z = self.out(z)                                           # MLP 残差式精炼
```
- `gate` = `Linear(3D→D) → ReLU → Dropout → Linear(D→3)`；
- `out` = `Linear(D→D) → ReLU → Dropout → Linear(D→D)`；
- **关键点**：`alpha` 是 `[B, 3]`，即**每个分子一组融合权重**（样本级/实例级动态），而非整个数据集一组全局权重。

**降级路径（向后兼容）** — `models/model.py:417-420`
```python
else:
    # fallback: original two-view fusion
    z_fused = torch.cat([z_struct, z_element], dim=-1)
    z_mol = self.shared_fusion_fc(z_fused)
```
- 当 `use_seq_view=0` 或数据里没有序列特征时，**退化为 FGHS 原始的双视图拼接**；
- 因此 `shared_fusion_fc`（`models/model.py:215`）被保留，保证消融实验可以干净地关掉新特性。

**融合权重的可观测性** — `models/model.py:415`
- 融合时把 `view_alpha` 存入 `self.last_view_alpha`，**目前仅存储、未被消费**（可视化/正则化尚未接入，见 §9 待办 T3）。

#### 涉及文件与超参数

| 文件 | 位置 | 内容 |
|---|---|---|
| `models/model.py` | `L121-156` | `TriViewFusion` 类 |
| `models/model.py` | `L208-212` | 模型内实例化 `self.tri_view_fusion` |
| `models/model.py` | `L299-315` | 三视图融合调用 + fallback |
| `args_parser.py` | `L112-113` | `--fusion_dropout` |

---

### 2.4 三个创新点的协同

```
   I1 序列视图         提供互补的"化学语言"信息，扩大表示空间的信息覆盖
        │
        ▼
   I3 动态融合         决定"每个分子、每个视图该占多少权重"（sample-level gate）
        │                     ▲
        │                     │  三视图必须先在语义上可比，融合才有意义
        ▼                     │
   I2 跨视图对齐       把三视图投影到公共空间，用结构视图做锚拉齐方向
```

设计逻辑：**I2 解决"可比性"→ I3 才能发挥"互补性"→ I1 提供"互补性的素材"**。
三者是「表示 → 对齐 → 融合」的流水线，缺一不可，因此消融实验必须三组一起做。

---

## 3. 代码改动清单（逐文件）

对比基准：`https://github.com/LeBron-spizike/FGHS`（`FGHS/` 目录，2026-12-15 拉取）

| 文件 | 改动性质 | 改动摘要 |
|---|---|---|
| `args_parser.py` | **改写** | 新增 19 个超参（序列视图 / 对齐 / 融合 / 元素视图 / 遗留 FP 参数） |
| `models/model.py` | **改写** | 三大创新点主体；类名 `FGHS`→`KRGTS`；签名扩展；**二阶梯度兼容性修复（§2.1f）** |
| `meta_learner.py` | **改写** | 对齐损失注入；task_id 类型修复；全量 PEP8 重构 |
| `dataset/dataset.py` | **改写** | SMILES 分词；PCBA + 9 个 ToxCast 数据集；调试打印 |
| `models/base_encoder.py` | **改写** | `forward_embedded()` 双重嵌入修复；edge_attr 范围校验 |
| `models/__init__.py` | **改写** | 导出名 `FGHS`→`KRGTS` |
| `models/maml.py` | 注释 | 补回上游 learn2learn 的版权声明与 docstring |
| `models/HGNN.py` | 注释 | 补回上游 docstring |
| `models/basic_block.py` | 注释 | 加 shebang |
| `learn_2learn/base_learner.py` | 注释 | 加 shebang |
| `run.py` | 注释 | `#modify` 标记 |
| `README.md` | **待更新** | 仍是 FGHS 原文，仅行尾符差异 |
| `models/relation.py` | 未改动 | 与基线完全一致 |
| `models/selector.py` | 未改动 | 与基线完全一致 |
| `models/loss.py` | 未改动 | 与基线完全一致 |
| `dataset/sampler.py` | 未改动 | 与基线完全一致 |
| `dataset/mol_features.py` | 未改动 | 与基线完全一致 |
| `dataset/element_view_utils.py` | 未改动 | 与基线完全一致（元素视图逻辑来自基线） |
| `explight.py` | 未改动 | 与基线完全一致 |
| `learn_2learn/init.py` | 未改动 | 与基线完全一致 |
| `experiments/fusion_analysis/` | **新增目录** | 三视图融合权重分布实验（6 个文件，见 §6） |

**从基线中删除的文件**：`meta_learner_2.py`、`models/visualize_tsne.py`（基线仓库中存在但本项目未引入）。

---

### 3.1 `args_parser.py`（89 → 140 行）

**新增参数分组**：

```python
# modify-element
--use_element_view      default=1   # 是否启用元素视图

# modify-seq-view
--use_seq_view          default=1   # 是否启用 SMILES 序列视图
--seq_max_len           default=128
--seq_vocab_size        default=512
--seq_emb_dim           default=128
--seq_num_layers        default=2
--seq_num_heads         default=4
--seq_ffn_dim           default=300
--seq_dropout           default=0.1

# modify-tri-view-align
--use_view_align        default=1   # 是否启用跨视图对齐损失
--view_align_w          default=0.01 # 对齐损失权重 λ
--view_proj_dim         default=300
--align_seq_w           default=1.0  # 结构↔序列对齐项权重
--align_element_w       default=1.0  # 结构↔元素对齐项权重

# 动态融合
--fusion_dropout        default=0.1
```

**遗留未使用参数**（`L32-42`，标记 `#modify-MLFGnn`，注释写着 "fingerprint view + cross-attention"）：

```python
--use_fp_view  --fp_dim  --fp_proj_dim  --fp_drop  --xattn_heads  --xattn_layers
```

> ⚠️ 经全仓 grep 确认：**这 6 个参数在 `args_parser.py` 之外没有任何引用**，即"指纹视图 + 交叉注意力"方案被**放弃**，改为采用 SMILES 序列视图。属于死代码，见 §9 待办 T2。

**注意**：`--seq_vocab_size` 默认 512，但实际词表只有 55 项。`SMILESTransformerEncoder` 中有 `input_ids.clamp(min=0, max=vocab_size-1)` 保护，不会越界，但 embedding 表有 87% 的行是死权重（可裁剪以省参数）。

---

### 3.2 `models/model.py`（151 → 561 行，改动最大）

**结构变化**：

| 位置 | 内容 | 说明 |
|---|---|---|
| `L12-46` | `StableTransformerBlock` | 新增 |
| `L50-119` | `SMILESTransformerEncoder` | 新增 |
| `L121-156` | `TriViewFusion` | 新增 |
| `L158-167` | `GCN` | 保留（基线遗留，实际未被调用） |
| `L170-...` | `class KRGTS(nn.Module)` | 由 `class FGHS` 改名 |
| `L175-182` | `self.mol_encoder` | 不变 |
| `L186-193` | `self.relation_net` | 不变 |
| `L197-206` | `self.seq_encoder` | **新增** |
| `L209-212` | `self.tri_view_fusion` | **新增** |
| `L215` | `self.shared_fusion_fc` | 保留（降级路径用） |
| `L218-234` | `struct_proj` / `element_proj` / `seq_proj` | **新增** |
| `L239-249` | 旧 `encode_mol` | **注释保留**（FGHS 原版两视图实现） |
| `L250-316` | 旧 `encode_mol`（三视图版） | **注释保留**（被 353 行版本取代） |
| `L317-350` | `multi_view_alignment_loss()` | **新增** |
| `L352-442` | `encode_mol(data, return_align_loss=False)` | **重写** |
| `L444-519` | `data_prepare()` | 返回值 5→6 元组 |
| `L521-526` | 旧 `get_embedding` | **注释保留** |
| `L527-535` | `get_embedding()` | 适配新签名 |
| `L538-560` | `forward()` | 返回值 5→6 元组 |

**`encode_mol` 的三分支逻辑**（`L352-442`）：

1. `z_struct` = GNN 编码结构视图（始终计算）；
2. `z_element` = GNN 编码元素视图（`use_element_view=1` 且数据有 `x_element` 时，否则 `z_element = z_struct`）；
3. `z_seq` = Transformer 编码序列视图（`use_seq_view=1` 且数据有序列特征时）；
4. **有序列** → `tri_view_fusion(z_struct, z_element, z_seq)`；**无序列** → `shared_fusion_fc(cat([z_struct, z_element]))`（退化到 FGHS）；
5. `return_align_loss=True` 时返回 `(z_mol, align_loss)`。

**与基线的另一个差异**：基线 `data_prepare` 返回 `origin_fuse = q_feat`（query 特征），基线 `forward` 也返回它，但基线代码里**从未被使用**。本项目直接用 `align_loss` 替换了该占位返回值。

---

### 3.3 `meta_learner.py`（407 → 846 行）

**功能性改动**（共 3 项）：

1. **`add_view_align_loss()`**（`L152-163`）—— 对齐损失注入的统一入口；
2. **`_task_to_int()`**（`L166-173`）—— **Bug 修复**：
   ```python
   # 基线：mask_task[self.train_task_range.index(task_id)] = False
   #      task_id 是 torch.Tensor 时，list.index(tensor) 行为不可靠
   # 修复：先转成 python int
   task_id_int = self._task_to_int(task_id)
   mask_task[self.train_task_range.index(task_id_int)] = False
   ```
   该修复在 `update_inner`（`L184`）、`sample_datas`（`L596`）、`sample_data`（`L666`）、`task_emb_get`（`L796`）四处生效。
3. **`forward` 返回值解包**（`L199, L222, L260, L455, L506`）—— 全部从 5 元组改为 6 元组。

**奖励解耦**（`L239-242, L274-276`）：

```python
# 基线
rewards.append(-self.cls_criterion(q_logit, q_label).detach())
# 本项目
query_cls_loss = self.cls_criterion(q_logit, q_label)
rewards.append(-query_cls_loss.detach())     # ← 只用分类损失，不含对齐项
```

**其余改动**：约 700 行为纯 PEP8 格式化（多行参数展开、`torch.where` 拆行、变量提取等），无逻辑变化。用 `diff -w -B` 可确认除上述 3 项外无语义差异。

---

### 3.4 `dataset/dataset.py`（253 → 294 行）

1. **SMILES 分词器**（`L23-65`）—— 见 I1；
2. **数据增强字段**（`L181-185`）；
3. **PCBA 数据集**（`L70`）：
   ```python
   'pcba': ['PCBA', 'pcba', 'pcba', -1, slice(0, 128), 118, 10],
   ```
   128 个任务，118 训练 / 10 测试；测试任务**取首尾各 5 个**（`L105-106`）：
   ```python
   self.train_task_range = list(range(5, self.total_tasks - 5))
   self.test_task_range  = list(range(5)) + list(range(self.total_tasks - 5, self.total_tasks))
   ```
   > ⚠️ `data/` 目录下**没有 `pcba.csv`**，该数据集目前无法运行，见 §9 待办 T4。
4. **9 个 ToxCast 子任务**（`L75-84`）：APR / ATG / BSK / CEETOX / CLD / NVS / OT / TOX21 / Tanguay，任务数从 14 到 146 不等；对应 CSV 已放入 `data/toxcast-*/`。
5. **调试输出**（`L244`）：`print(f"[DEBUG] fingerprint shape: ...")`。

---

### 3.5 `models/base_encoder.py`（325 → 414 行）—— **双重嵌入 Bug 修复（重要）**

#### 问题描述

基线的 `GNN_Encoder.forward` 先在外部做了原子 embedding 查找：

```python
x = self.gnn.x_embedding1(x[:, 0].long()) + self.gnn.x_embedding2(x[:, 1].long())
atom_rep = self.gnn(x, edge_index, edge_attr)      # ← 传入的已经是 embedding 后的向量
```

但 `GNN.forward` 内部**又做了一次同样的 embedding 查找**：

```python
def forward(self, *argv):
    ...
    x = self.x_embedding1(x[:, 0].long()) + self.x_embedding2(x[:, 1].long())   # ← 重复！
```

由于 `x` 此时已经是 `emb_dim=300` 维的**浮点**向量，`x[:, 0].long()` 取的是**第 0 列的浮点值**当原子序数索引、`x[:, 1].long()` 取第 1 列当手性索引 —— 语义完全错误。

#### 实际影响（已实测验证）

Xavier 初始化的 embedding 取值范围约 `±0.13`，而 `.long()` 是**向零截断**，因此：

```
x_emb[:,0] 取值范围: -0.0570 -> 0.0755   →  .long() 全部为 0
x_emb[:,1] 取值范围: -0.1651 -> 0.0406   →  .long() 全部为 0

修复后  : 5 个原子 → 5 个互不相同的 embedding   ✅
原始路径: 5 个原子 → 1 个完全相同的 embedding  ❌ 全部塌缩为同一常量向量
```

> 🔴 **实测结论**：在原始 FGHS 代码中，**全部分子的所有原子节点都塌缩成了同一个常量向量**，原子类型（atomic number）与手性（chirality）信息在进入 GNN 之前就已完全丢失。
> 幸存下来的只有**键级特征**（bond type / bond direction 经 `GINConv` 的边嵌入仍有效）。
>
> 也就是说，**FGHS 论文头号贡献「细粒度表示学习」的节点侧部分，在公开代码里实际是失效的**。

#### 修复

新增 `GNN.forward_embedded()`（`L290-318`），接收**已 embedding** 的 `x`，跳过重复查表；`GNN_Encoder.forward` 改调它（`L403`）：

```python
# modify-fix-double-embedding
atom_rep = self.gnn.forward_embedded(x, edge_index, edge_attr)
```

同时新增 **edge_attr 范围校验**（`L384-397`），在越界时给出明确报错而不是静默错误索引。

#### ⚠️ 该修复对实验的影响（必读）

这是一个**改变模型实质**的修复，而非无关紧要的清理：

| | 原子类型/手性特征 | 键型/键方向特征 |
|---|---|---|
| 原始 FGHS 公开代码 | ❌ 完全失效（塌缩为常量） | ✅ 有效 |
| 本项目（修复后） | ✅ 有效 | ✅ 有效 |

因此：
- **本项目的 E0（`--use_seq_view 0 --use_view_align 0`）不等于论文中的 FGHS 行**，而是「修好细粒度特征后的 FGHS」，性能很可能**高于**论文报告的 FGHS；
- 论文中的对比应以**论文报告的 FGHS 数字**为准，同时**额外报告修复前后的差异**，这本身就是一个有价值的发现（可作为工作二的一部分论述）；
- 「w/o FG」消融项必须重新定义（是"去掉细粒度特征"还是"去掉双嵌入修复"），二者含义完全不同。

> 📌 建议：保留原始（有 bug 的）编码器为开关，例如 `--fix_double_embedding {0,1}`，以便在实验中直接对比修复前后的 ROC-AUC。

---

### 3.6 `models/__init__.py`（`L2`）

```diff
-from .model import FGHS
+from .model import KRGTS
```

`meta_learner.py:13` 的 `from models.model import KRGTS` 与之对应。

---

### 3.7 注释/文档类改动

- `models/maml.py`：补回 learn2learn 上游的 **Copyright Notice（GSK / Debajyoti Datta 等）** 与 `maml_update` / `MAML` / `adapt` / `clone` 的完整 docstring；
- `models/HGNN.py`：补回 `SelfAttention`（A Structured Self-Attentive Sentence Embedding, ICLR 2017）、`BondFloatRBF`、`HGNN` 的 docstring；
- `models/basic_block.py`、`learn_2learn/base_learner.py`：加 shebang；
- `run.py:84`：加 `#modify` 标记。

---

## 4. 新增数据集与实验设置

### 4.1 数据集清单

| 数据集 | 化合物数 | 总任务 | 训练任务 | 测试任务 | 类别分布（正样本率） | 状态 |
|---|---:|---:|---:|---:|---|---|
| Tox21 | 7 831 | 12 | 9 | 3 | 7.52% | ✅ CSV 已就位 |
| SIDER | 1 427 | 27 | 21 | 6 | 56.76% | ✅ CSV 已就位 |
| MUV | 93 127 | 17 | 12 | 5 | 0.20% | ✅ CSV 已就位 |
| PCBA | — | 128 | 118 | 10 | — | ❌ **缺 `pcba.csv`** |
| ToxCast-APR | — | 43 | 33 | 10 | — | ✅ CSV 已就位 |
| ToxCast-ATG | — | 146 | 106 | 40 | — | ✅ CSV 已就位 |
| ToxCast-BSK | — | 115 | 84 | 31 | — | ✅ CSV 已就位 |
| ToxCast-CEETOX | — | 14 | 10 | 4 | — | ✅ CSV 已就位 |
| ToxCast-CLD | — | 19 | 14 | 5 | — | ✅ CSV 已就位 |
| ToxCast-NVS | — | 139 | 100 | 39 | — | ✅ CSV 已就位 |
| ToxCast-OT | — | 15 | 11 | 4 | — | ✅ CSV 已就位 |
| ToxCast-TOX21 | — | 100 | 80 | 20 | — | ✅ CSV 已就位 |
| ToxCast-Tanguay | — | 18 | 13 | 5 | — | ✅ CSV 已就位 |

> ToxCast 的任务切片统一为 `slice(1, N)`（跳过第 0 列），smiles 列索引为 0。

### 4.2 预训练权重

`pretrained/supervised_contextpred.pth`（7.45 MB）—— 上下文预测预训练的 GNN 编码器，通过 `--mol_pretrain_load_path` 加载到 `GNN_Encoder.gnn`（`models/base_encoder.py:350-352`）。

> ⚠️ 该权重是给**原始 GIN 结构**训练的。改动后的 `forward_embedded` 与原 `forward` 在参数上完全兼容（同一套 `gnns` / `batch_norms` / `x_embedding*`），因此**可以直接加载**，但需实测确认精度不降。

### 4.3 训练超参（默认值，与 FGHS 论文一致）

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--mol_num_layer` | 5 | GIN 层数 |
| `--emb_dim` | 300 | 隐层维度 |
| `--mol_graph_pooling` | mean | 池化方式 |
| `--mol_gnn_type` | gin | GNN 类型 |
| `--mol_dropout` | 0.2 | |
| `--rel_layer` / `--rel_hidden_dim` | 2 / 128 | 关系网络 |
| `--rel_top_k` | `n_support - 1` | 支持集内 top-K 相似样本 |
| `--rel_dropout` / `--rel_pre_dropout` | 0.4 / 0.1 | |
| `--inner_lr` / `--meta_lr` | 0.5 / 1e-3 | MAML 内 / 外 |
| `--second_order` | 1 | 二阶 MAML |
| `--inner_update_step` | 1 | 内循环步数 |
| `--inner_tasks` | 10 | 每 episode 的任务数 |
| `--episode` | 2000 | |
| `--n_support` / `--n_query` | 10 / 16 | |
| `--eval_step` | 10 | |
| `--nce_t` / `--contr_w` | 0.08 / 0.05 | 对比损失温度 / 权重 |
| `--pool_num` | 10 | 任务池大小 |
| `--auxi_lr` / `--auxi_gamma` | 5e-4 / 0.95 | 辅助采样器 |

---

## 5. 验证状态

| 项目 | 状态 | 说明 |
|---|---|---|
| 依赖环境 | ✅ 通过 | `KRGTS` 环境：torch 2.3.1+cu118 / PyG 2.6.1 / rdkit 2023.03.2 / CUDA 可用 |
| 数据预处理 | ✅ 通过 | Tox21 7831 分子，SMILES 分词 + 元素视图 + 指纹/官能团提取全部正常（`extract finish!`，fingerprint shape 2214 ✅） |
| **🔴 端到端训练** | ✅ **修复后通过** | **原始代码在此崩溃**（二阶梯度 + 融合 SDPA 算子不兼容），见 §2.1(f)；修复 `need_weights=True` 后训练与评测均正常 |
| 三视图前向 | ✅ 通过 | 序列视图张量在 PyG `Batch` 下的形状还原正确 |
| 对齐损失数值 | ✅ 通过 | 余弦相似度对齐项参与 inner/outer loss，无 NaN |
| 动态融合 | ✅ 通过 | 门控输出 `[B, 3]`，逐样本权重正常 |
| 双重嵌入修复 | ✅ 已实测验证 | 原始路径下所有原子塌缩为同一常量向量；修复后原子嵌入互不相同（见 §3.5） |
| **融合权重分布实验（10-shot）** | ✅ **已完成（单 seed）** | 3 数据集 × 1000 ep × seed0 采集完成（12-15 23:30）；坍塌轨迹、三联图、CSV、统计表齐全（§6.4 / §6.12） |
| **1-shot 融合权重探针** | ✅ **已完成（单 seed）** | `run_1shot_probe.sh`：3 数据集 × 1000 ep × seed0 采集完成（12-16 23:32），1-shot 图/表 + per-view diag 已出（§6.15）；**结果：三数据集全部坍塌到元素视图** |
| **单视图 one-hot 消融（diag）** | ✅ **10-shot 已完成 / 1-shot 已出数** | 10-shot ep200/final × 3 eval seed × 3 数据集（`outputs/diag/`，§6.13）；1-shot 3 seed JSON 已产出，但 `per_view_summary.md` 尚未合并 1-shot 行 |
| **多 seed 正式训练** | ❌ **未开始** | 现有权重均为 seed0（diag 的 seed0/1/2 只是同一 checkpoint 的评测种子） |
| **正式实验结果（主模型 AUROC）** | 🟠 **已手动停止** | 2026-12-18 16:14 因性能不再提升手动停掉队列：tox21 1-shot / 10-shot 已完成（best 0.86003 / 0.85077，见 `result/`）；sider 1-shot 在 1971/2000 轮处停止（best 0.84788，未跑完、无结果文件）；sider 10-shot 与 MUV 两项未跑 |
| **消融实验（E0–E8）** | 🟠 **部分就绪** | E7 的门控防坍塌正则已实现并接入实验链（见 §6.16 / T16），200-ep 对照实验运行中；E0b（T5b 开关）、E6（T17 `fusion_layer` 修复）仍未实现；其余消融未开始 |
| **README 更新** | ❌ **未做** | 仍是 FGHS 原文 |

**主实验串行队列（2026-12-17 11:30:58 启动，2026-12-18 16:14 手动停止）**

命令统一为：`python run.py --dataset {ds} --n_support {1,10} --episode {2000|1000} --eval_step 20 --train_auxi_task_num {num} --test_auxi_task_num {num}`
（tox21/sider `episode=2000`、muv `episode=1000`、`eval_step=20`，默认 `random_seed=0`）。
> 11:23 曾按 `eval_step=10` 启动过一次，跑到 ep30 后按新设置停止并丢弃结果，11:30:58 以新参数重启（日志已覆盖）。

| 顺序 | 配置 | num | episode / eval_step | 状态 | 日志 |
|---:|---|---:|---|---|---|
| 1 | tox21 1-shot | 7 | 2000 / 20 | ✅ 完成（11:30:58–17:59:56，6h29m，rc=0；**best AUROC = 0.86003**，已写入 `result/tox21_1shot.txt`） | `logs/main/tox21_1shot.log` |
| 2 | tox21 10-shot | 7 | 2000 / 20 | ✅ 完成（12-17 17:59:56–12-18 04:52:48，10h53m，rc=0；**best AUROC = 0.85077**，已写入 `result/tox21_10shot.txt`） | `logs/main/tox21_10shot.log` |
| 3 | sider 1-shot | 17 | 2000 / 20 | 🛑 **手动停止**（16:14 在 1971/2000 轮处终止；best=0.84788，未跑完，`result/sider_1shot.txt` 不存在） | `logs/main/sider_1shot.log` |
| 4 | sider 10-shot | 17 | 2000 / 20 | ❌ **未跑**（队列已停） | — |
| 5 | muv 1-shot | 2 | 1000 / 20 | ❌ **未跑**（队列已停） | — |
| 6 | muv 10-shot | 2 | 1000 / 20 | ❌ **未跑**（队列已停） | — |

> 停止原因：tox21 两项在 ep120/ep340 之后分数不再提升，继续跑意义有限；同时 MUV 默认协议单次评测约 45 min，代价过高。`KRGTS-cx` / `zzm` 的其它进程未受影响。

- **合法性核对**：过滤后的训练任务数 tox21=9 / sider=21 / muv=12，`train_auxi_task_num = min(num, len-1)`，故 7/17/2 均在合法范围内，不会报错。
- **并发策略**：每次只跑一个，避免 §6.7 的三进程 OOM；GPU 上另一进程为他人任务（`zzm` Mamba，~1.4 GB），无影响。
- **⚠️ 已知风险**：
  1. **MUV 极慢**：`test_step`（`meta_learner.py:386`，`inductive=True`）的 query 是"除 support 外全部剩余分子"，5 个测试任务 × ~9.3 万分子 ⇒ 12-15 冒烟实测单次 eval 约 **45 min**，`eval_step=20`、`episode=1000` 时 50 次 eval ≈ **37.5 h + 训练 ~2.5 h ≈ 40 h/次**（1-shot 与 10-shot 相同）。未修 T21 前 MUV 仍会很慢。
  2. **MUV 评测意义弱**：默认协议下正样本仅剩 14–29 个 / 9.3 万，AUROC 噪声大、接近随机（§6.13 实测约 0.53），且该协议与 `eval_per_view.py` 的类别平衡 query 不一致（T21）。
  3. **无断点续跑**：`run.py` 不支持 `--resume`，依赖 tmux 保活（会话 `main`）；运行期间不要再并行开其它 GPU 重任务。
- **耗时预估**（单 seed，`eval_step=20`）：tox21 ~6–7 h/次，sider ~13–15 h/次，muv ~40 h/次 ⇒ 6 个配置全部串行约 **5–6 天**。

**已执行的验证命令**：

```bash
# 端到端冒烟测试（数据已预处理，重跑约 1 分钟）
python run.py --dataset tox21 --n_support 10 --episode 2 --eval_step 1 --workers 8
```

**冒烟测试输出**（退出码 0）：
```
INFO - 1 | score: 0.62432, best_score: 0.62432
INFO - 2 | score: 0.70813, best_score: 0.70813
INFO - best score: 0.70813
→ result/tox21_10shot.txt: --dataset tox21 --n_support 10 ...: 0.7081268154072721
```
> 该分数**没有参考意义** —— 仅训练了 2 个 episode（正式设置是 2000），模型基本处于随机初始化状态。此处只用于验证**代码路径可跑通、无 NaN、无崩溃**。

---

## 6. 实验：三视图动态融合权重分布分析

> 目的：为创新点 **I3（动态融合）** 提供**直接证据** —— 证明融合权重确实是
> **逐样本自适应**的，而不是退化成固定的三等分拼接。
> 该实验同时是对 I1 / I2 的间接佐证：如果序列视图没有价值，
> 门控学会把它的权重压到 0，模型就退化成 FGHS。

### 6.1 代码位置与设计约束

新目录：[`experiments/fusion_analysis/`](experiments/fusion_analysis/)

```
experiments/fusion_analysis/
├── fusion_common.py             # 共用工具：构造超参 / 训练 / 采集 α / 落盘
├── collect_fusion_weights.py    # 主脚本：训练 → 采集 α → 存 .npz
├── plot_fusion_weights.py       # 绘图：三联图 + CSV 表格视图
├── make_final_figure.py         # 参考图同款三联图（A 雷达 / B token 注意力 / C 热力图）
├── plot_token_attention.py      # 附加：序列视图 token 级注意力可视化
├── summarize_results.py         # 采集数据 → 论文可用的统计表
├── run_all.sh                   # 三个数据集一键跑
├── run_seeds.sh                 # 多 seed 采集（≥3 seed，结果自动合并；已备好但未跑）
├── run_1shot_probe.sh           # 1-shot 探针（3 数据集 1000 ep → 采集 + per-view diag + 1-shot 图/表）
├── run_early_dynamics.sh        # 早段动态采样（短跑 + 每 10 ep 存快照，尚未运行，见 T18）
├── run_muv_after.sh             # MUV 显存队列（等 tox21/sider 跑完再独占显存）
├── finalize.sh                  # 采集结束后自动出图 + 出表
├── eval_per_view.py             # 单视图 one-hot 消融（门控强制 one-hot 的 meta-test AUROC）
├── diagnose_gate.py             # 门控坍塌诊断（嵌入范数 / logits / softmax 饱和度）
├── measure_alpha_trajectory.py  # 坍塌轨迹：逐个里程碑 checkpoint 复测 α
├── plot_alpha_trajectory.py     # 坍塌轨迹图
├── update_progress_dynamism.py  # 采集结果 → 自动回填本文件 §6.4 的统计表
├── snapshot_ckpts.py            # 里程碑权重快照（防中断）
├── test_resume.py               # 训练状态存取的单元测试（不占 GPU）
├── tmux_run.sh                  # 在 tmux 会话里跑（断网不中断）
├── tmux_status.sh               # 查看 tmux 会话 / 训练进度
├── README.md                    # 详细用法
├── logs/                        # 训练日志
└── outputs/{weights,weights_1shot,weights_ep200,trajectory,diag,figures}/  # 采集数据、诊断与产出图
```

**核心约束：不修改项目主模型代码，只复用调用。**

| 复用方式 | 具体做法 |
|---|---|
| 模型 | `from models.model import KRGTS` —— 原样调用，未改一行 |
| 元学习 | `from meta_learner import MetaLearner` —— 直接用 `train_step` 做元训练 |
| 数据 | `from dataset import FewshotMolDataset, dataset_sampler` |
| 超参 | `from args_parser import args_parser` —— 通过临时替换 `sys.argv` 注入实验级覆盖项，**默认值永远与主仓一致、不会漂移** |
| 日志 | `from explight import set_seed, save_model, load_model, initialize_exp` |

**融合权重 α 的获取方式（关键）**：
`KRGTS.encode_mol` 在前向时把门控输出写入 `self.last_view_alpha`（形状 `[B, 3]`）。
本实验**只读取**它（`model.last_view_alpha`，经 `BaseLearner.__getattr__` 转发到
`self.module`），**不触碰写入逻辑**。

由于 `data_prepare` 中 `encode_mol(s_data)` 在 `encode_mol(q_data)` 之前，
所以一次前向后读到的 `last_view_alpha` 正是 **query 分子**的融合权重 —— 即模型
真实推理时的分布。

### 6.2 采集流程

`collect_fusion_weights()` 完整复刻 `MetaLearner.test_step` 的流程，区别只在最后一步：

1. 采样 support / query（`dataset_sampler`，`inductive=True`）；
2. 用训练好的 task embedding 采样辅助任务（`sample_auxiliary`）；
3. MAML 内循环在 support 上适配（`model.adapt`），内循环损失 = 分类损失 + 对齐损失；
4. 在 query 上前向，读取 `last_view_alpha` 收集 α。

因此采集到的 α **与模型真实推理时的融合行为完全一致**。

### 6.3 产出图结构

有**两套**产出图，Panel A / C 完全一致，只有 Panel B 不同：

| 面板 | `plot_fusion_weights.py` | `make_final_figure.py`（参考图同款，推荐投稿） |
|---|---|---|
| **Panel A** | 雷达图（每数据集一张，轴 = meta-test 任务） | 同左 |
| **Panel B** | 小提琴图（每数据集一张，3 个视图） | **token 级注意力**：SMILES token 色带 + 该分子的三视图融合权重条 |
| **Panel C** | 热力图（行 = 视图，列 = 全部任务，按数据集分组） | 同左 |

各面板回答的问题：

| 面板 | 形式 | 回答的问题 |
|---|---|---|
| **Panel A** | 雷达图（每数据集一张，轴 = meta-test 任务） | **逐任务**：哪个视图在哪个任务上被偏好？ |
| **Panel B** | 见上表 | **逐分子**：融合是"动态"还是接近固定权重？模型在看 SMILES 的哪些 token？ |
| **Panel C** | 热力图（行 = 视图，列 = 全部任务，按数据集分组） | **汇总**：各视图的平均贡献占比 |

**配色与制图规范**（依据 `dataviz` 技能规范，非随手调色）：

* 三视图用分类色槽 1/2/3 —— 蓝 `#257de0` / 橙 `#f47230` / 青 `#00b894`，
  已用 `validate_palette.js` 跑过 **all-pairs** 校验：
  最差 CVD ΔE **12.6**（deutan）、正常视觉 ΔE **23.0**，全部通过；
  橙/青对白底对比度 < 3:1 触发 **relief rule** → 图中配了图例 + 顶点直接标注，
  identity 不由颜色单独承载；
* Panel C 用**单色相顺序色阶**（蓝，浅→深）而非彩虹色 —— α 是量级不是极性；
* 虚线**只**用于参考线（"均匀分配 1/3"），网格线一律实线细线；
* 单元格数值标注同时充当**表格视图**，另导出 `fusion_weights.csv`；
* 中文字体自动探测（Noto Sans CJK / Droid Sans Fallback），无 CJK 字体时自动回退英文标签。

### 6.4 量化"动态性"的统计量

除了图，实验还会输出几个直接回答"融合到底有多动态"的统计量
（`{...}_summary.json` 的 `dynamism` 字段）：

| 统计量 | 含义 |
|---|---|
| $H(\bar\alpha)$ | 平均权重分布的熵。越大 = 整体上某视图越占优（**任务级偏好强**），上限 $\ln 3 = 1.0986$ |
| 逐分子熵的均值 | 单个分子上权重越"硬"（集中在某视图）则越小 |
| 逐分子熵的标准差 | **越大 = 融合越随样本变化**（样本级自适应明显） |
| argmax 主导占比 | 每个视图作为 argmax 的分子比例（注意：≠ 平均 $\alpha$） |

> 复现方式：`experiments/fusion_analysis/summarize_results.py` 直接读
> `outputs/weights/*.npz` 里的**逐分子 α** 现算所有统计量（不依赖 summary json 的
> 字段版本，因此新旧数据都能用），并输出论文可直接粘贴的 markdown 表：
> ```bash
> python summarize_results.py --out outputs/figures/fusion_summary.md
> ```

用短训练模型（Tox21 20 ep / SIDER 5 ep / MUV 5 ep）实测：

| 数据集 | $H(\bar\alpha)$ | 逐分子熵 均值±std | 主导视图占比（结构/元素/序列） |
|---|---:|---:|---|
| Tox21 | 1.096 | 1.076 ± 0.085 | 0.747 / 0.033 / 0.220 |
| SIDER | 1.052 | 1.029 ± 0.151 | 0.000 / 0.010 / **0.990** |
| MUV | 1.020 | 0.913 ± 0.236 | 0.475 / 0.000 / 0.525 |

**读法**：
- **SIDER** 上 99% 的分子由**序列视图**主导 —— 该数据集是药物副作用预测，
  子串级模式（`C(=O)N`、`c1ccccc1` 之类）信息量大，序列视图确实被用上了；
- **MUV** 呈**双峰**（结构 0.475 / 序列 0.525，元素几乎为 0），且逐分子熵的标准差最大
  （0.236）—— 说明 MUV 的不同分子被门控分成了两类偏好，是"逐样本自适应"的直接证据；
- **Tox21** 的元素视图占比仅 0.033，说明在多数毒性任务上元素先验几乎没被选中。

> ⚠️ 上面三行是**短训练**下的初步观察（Tox21 20 ep / SIDER 5 ep / MUV 5 ep）。

#### 1000-episode 正式结果

<!-- BEGIN:FINAL_DYNAMISM_TABLE -->
| 数据集 | 训练长度 | 平均 $\alpha$（结构/元素/序列） | $H(\bar\alpha)$（上限 1.099） | 逐分子熵 均值±std | argmax 主导的分子占比（结构/元素/序列） |
|---|---|---|---:|---:|---|
| Tox21 | **1000 ep** | 0.000 / 1.000 / 0.000 | **0.0001** | **0.0001 ± 0.0013** | 0.000 / 1.000 / 0.000 |
| Tox21 | 200 ep（对照） | 0.191 / 0.530 / 0.279 | 1.0085 | 0.9518 ± 0.2223 | 0.013 / 0.958 / 0.029 |
| SIDER | **1000 ep** | 0.000 / 0.997 / 0.003 | **0.0231** | **0.0009 ± 0.0194** | 0.000 / 0.996 / 0.004 |
| SIDER | 200 ep（对照） | 0.031 / 0.933 / 0.036 | 0.2907 | 0.2121 ± 0.1965 | 0.001 / 0.986 / 0.013 |
| MUV | **1000 ep** | 0.000 / 0.000 / 1.000 | **0.0000** | **0.0000 ± 0.0000** | 0.000 / 0.000 / 1.000 |
| MUV | 200 ep（对照） | 0.000 / 0.000 / 1.000 | 0.0001 | 0.0000 ± 0.0015 | 0.000 / 0.000 / 1.000 |
<!-- END:FINAL_DYNAMISM_TABLE -->

> 这一段由 `experiments/fusion_analysis/update_progress_dynamism.py` 在采集结束后
> 自动重算并回填（`finalize.sh` 会调用它），因此表里的数字永远与 `outputs/weights/`
> 里的实际数据一致。

**这组对照是本实验最有说服力的结果**：

- **1000 episode**：$H(\bar\alpha) = 0.0001$（理论下限 0），逐分子熵的 std 只有 **0.0013**
  ⇒ 门控输出退化成**常数**，完全饱和；
- **200 episode**：$H(\bar\alpha) = 1.009$（接近上限 1.099），逐分子熵 std **0.222**
  ⇒ 三视图权重在不同分子上差异明显，**动态融合真实存在**。
  （注意：argmax 占比上元素视图已占 95.8%，序列视图只占 2.9% ——
  说明"动态性"主要体现在**权重的连续变化**上，而不是"谁当主导"，这一点见 §6.12。）

结论：**动态融合是真的，但当前实现在长训练下会坍塌**。
论文里应当**同时**给出这两组数字与坍塌轨迹（详见 §6.12）。

### 6.5 附加：序列视图的 token 级注意力（参考图 Panel B 的对应物）

参考图的 Panel B 是"模型在看哪里"（3D 结合位点 + 注意力热图）。在分子性质预测里，
最贴近的可视化是**序列视图在 SMILES 的哪些 token 上用力**：
[`experiments/fusion_analysis/plot_token_attention.py`](experiments/fusion_analysis/plot_token_attention.py)

实现要点：

* 运行时给 `models.model.StableTransformerBlock.forward` 打**等价补丁**，
  保留 `nn.MultiheadAttention` 返回的注意力矩阵（原实现丢弃了它）。
  补丁与原实现数学逐行一致，**实测输出最大绝对差 = 0.000e+00**，
  即打补丁不改变模型数值，只多留一个变量 —— 仍然满足"不动模型代码"的约束；
* 前向走 `MetaLearner` 的**真实推理路径**（同样的相似度矩阵、同样的任务节点）；
* 每个 token 的权重 = 有效 query 位置上"被接收到的注意力"的均值；
* 产出：每个分子一条 SMILES token 色带，深浅 = 注意力权重，
  并标注该分子的序列视图融合权重 α_seq。

[`experiments/fusion_analysis/make_final_figure.py`](experiments/fusion_analysis/make_final_figure.py)
把这个结果与 Panel A / C **合成一张**参考图同款的三联图：
左边是 token 色带，右边是该分子的三视图融合权重堆叠条
（结构 / 元素 / 序列，三段和为 1）。
挑分子时按 **α_seq 从大到小**排序 —— 优先展示"序列视图真的被用上了"的分子，
最能说明"动态融合"不是摆设。`finalize.sh` 会在采集结束后自动调用它。

**定性观察（Tox21 ep200 模型，meta-test task 9）**：
注意力明显集中在**杂原子**上 ——

| 分子 | SMILES | 注意力最高的位置 |
|---|---|---|
| M1 | `CCOc1ccc2nc(S(N)=O)=O)sc2c1` | O（醚氧）、S（磺酰胺 S）、N、O（羰基） |
| M3 | `CC(O)P(=O)(O)O` | O（羟基）、P、多个 O（磷酸基） |
| M4 | `CC(C)OOC(C)CCC(C)OOC(C)C` | O（过氧键两侧） |
| M5 | `O=S(=O)Clc1ccccc1` | O、S（磺酰基） |

也就是说，**序列视图把权重压在了与性质相关的官能团 / 药效团上**
（这正是 FGHS 论文「未来工作」里说的"化学语言层面的高层语义"）。
这为创新点 I1 提供了比"权重数值"更直观的定性佐证。

### 6.6 输出数据格式

`outputs/weights/{dataset}_{n}shot_seed{seed}.npz`：

| 键 | 形状 | 含义 |
|---|---|---|
| `task_ids` | `[n_task]` | meta-test 任务 id |
| `alphas` | `[n_task, n_mol, 3]` | **逐分子**融合权重，三列 = 结构 / 元素 / 序列 |

另附 `{...}_summary.json`：全局均值/标准差 + 逐任务均值。

### 6.7 运行状态

| 数据集 | 预处理 | 训练（10-shot） | 采集 α（10-shot） | 1-shot 探针（训练 + 采集） |
|---|---|---|---|---|
| Tox21 (7831 分子) | ✅ | ✅ 1000 ep | ✅ 1536 分子 | ✅ 1000 ep / 1536 分子（12-16 15:37） |
| SIDER (1427 分子) | ✅ | ✅ 1000 ep | ✅ 3072 分子（补采，见下） | ✅ 1000 ep / 3072 分子（12-16 20:07） |
| MUV (93 127 分子) | ✅（约 45 min） | ✅ 1000 ep（12-15 23:29 完成） | ✅ 2560 分子（12-15 23:30） | ✅ 1000 ep / 2560 分子（12-16 23:32） |

> **当前进度（2026-12-18 现场核对）**：以上训练/采集**均已结束，无进程在跑**（tmux `fusion` 会话已关闭）。
> - **10-shot**：采集 + 坍塌轨迹（`outputs/trajectory/`）+ 三联图/CSV + per-view diag（3 个评测 seed）全部完成；
> - **1-shot**：`run_1shot_probe.sh` 全流程跑完（采集 → per-view diag 3 seed → `fusion_weights_1shot.*` → `fusion_summary_1shot.md`，最后产物 12-16 23:50）；
> - **尚未做**：≥3 seed 训练（现有权重全部只有 seed0）、E0/E0b 基线与 E1–E8 消融、T18 早段动态。主实验 T6 已于 12-18 16:14 手动停止（见 §5）。

> **⚠️ 显存调度（实测踩坑）**：三个数据集**同时**跑会 `CUDA Out of Memory`。
> 原因是 MUV 的指纹矩阵（93 127 × 2214 float ≈ 825 MB）+ SMILES 序列特征
> （93 127 × 128 int64 ≈ 95 MB）**常驻 GPU**，再加上 `MetaLearner` 里
> `self.finger_vec` 又整份 stack 了一份。三进程叠加后在 `model.adapt` 的
> 二阶反向处 OOM 崩溃。
> 调度策略已改为：**tox21 / sider 并行 → MUV 独占显存**（`run_all.sh` 与
> `run_muv_after.sh` 均已按此实现）。单进程跑 tox21 时约 7 s/episode，
> 两进程并行约 13 s/episode。
>
> 每 200 episode 存一次中间权重，即使提前中断也有可用模型。
>
> **⚠️ CPU 核数约束（实测）**：本机只有 **4 个 CPU 核**。元学习的 CPU 侧开销不小
> （`compute_similarity_chunk` 要对 2214 维指纹做大矩阵乘、`dataset_sampler` 也占 CPU），
> 两个采集进程各吃满 1 核。此时再开第三个进程（哪怕是纯 CPU 版）会把训练拖慢一半以上 ——
> 实测 sider 的推进速度从 ~13 s/ep 掉到 >20 s/ep。**跑实验时不要并行开别的重活。**

#### 踩坑：MUV 的显存队列把 SIDER 的**采集阶段**挤爆了

**现象**：SIDER 训练正常跑完 1000 episode、权重也存下来了，但紧接着的
「采集 α」阶段 `CUDA Out of Memory` 崩掉，没能写出 `.npz`。

**根因**（调度逻辑本身的缺陷，不是偶然）：

1. `run_muv_after.sh` 的放行条件只是「**当前空闲显存 ≥ 12 GB**」；
2. tox21 在 20:00 结束 → 空闲显存涨到 ~13 GB → 队列立刻拉起 MUV；
3. 但 **SIDER 还在跑**（占 11 GB），于是变成 SIDER(11 GB) + MUV(11 GB) = 22 GB；
4. 训练阶段显存占用是**平稳**的，两个进程挤一挤还能跑；
   但 SIDER 结束训练后进入**采集阶段** —— 那一步要拿 512 个 query 分子
   过一遍模型（`multi_head_attention_forward` 里还要 softmax 分配显存），
   **瞬时峰值比训练高**，此时只剩 ~2.6 GB → OOM。

**修复**：
- `finalize.sh` 增加了**完整性检查 + 自动补采**：任何数据集如果有 `.pkl` 却缺 `.npz`，
  就用 `--ckpt` 直接补采（不重训）。本次 SIDER 就是这样补回来的
  （CPU 上跑了 3.5 min，3072 个分子）。
- 更根本的调度修法（**待办 T19**）：`run_muv_after.sh` 的放行条件应当是
  「**没有其它采集进程在跑**」或「空闲显存 ≥ 12 GB **且** 留出 ≥ 8 GB 给并发采集的峰值」，
  而不能只看瞬时空闲显存。

> 这次故障也验证了 §6.11 的两件设计是有效的：
> ① 每 200 episode 的里程碑快照让"训练已完成但采集失败"不会丢模型；
> ② `--resume` 让 MUV 即使中途被打断也能从 ep400 精确续跑。

**先用短训练（Tox21 20 ep / SIDER 5 ep / MUV 5 ep）跑通了全链路**，
产出图见 [`experiments/fusion_analysis/outputs/preliminary/`](experiments/fusion_analysis/outputs/preliminary/)。
短训练模型的初步观察：

* 序列视图在 **SIDER** 上平均权重最高（≈0.44–0.45，6 个任务全部最高），
  与该数据集"药物副作用"任务更依赖子串模式的经验一致；
* **Tox21** 三视图接近均衡（结构 0.32–0.39 / 元素 0.29–0.30 / 序列 0.32–0.37）；
* **MUV** 内部差异最大：T2 任务上结构视图占到 0.70、元素视图降到 0.08，
  说明门控**确实随任务改变偏好**，不是固定权重；
* Panel B 的小提琴普遍较宽（例如 Tox21 结构视图 std≈0.07、序列视图 std≈0.08），
  说明权重**逐分子变化**，而非一个固定的三等分。

> ⚠️ 以上为**短训练**下的初步观察，仅用于验证流程与图的可读性，
> 正式结论须以 1000-episode 模型为准。

### 6.8 产出文件

| 路径 | 内容 |
|---|---|
| `experiments/fusion_analysis/outputs/preliminary/figures/` | **预备版**图（短训练，仅验证流程与可读性） |
| `experiments/fusion_analysis/outputs/weights/` | 正式采集数据（`.npz`）+ 模型权重（`.pkl`，不入库）；两者同目录，`--out_dir` 统一控制 |
| `experiments/fusion_analysis/outputs/weights_1shot/` | **1-shot 探针**采集数据与权重（`{ds}_1shot_seed0.{npz,pkl,state.pkl,summary.json}`），见 §6.15 |
| `experiments/fusion_analysis/outputs/weights_ep200/` | **ep200 快照**采集的 α —— 动态融合真正生效的那一版（§6.12） |
| `experiments/fusion_analysis/outputs/trajectory/` | 坍塌轨迹测量结果（`*.json`，含逐分子原始 α） |
| `experiments/fusion_analysis/outputs/diag/` | 单视图 one-hot 消融结果（`*_perview_seed*.json`、`per_view_summary.md`、`*_final.txt`） |
| `experiments/fusion_analysis/outputs/ckpt_snapshots/` | 每 200 episode 的里程碑权重（用于轨迹复测） |
| `experiments/fusion_analysis/outputs/figures/` | 正式图（PNG 300dpi + 矢量 PDF + CSV 表格视图） |

`finalize.sh` 会自动产出：

| 文件 | 对应 checkpoint | 含义 |
|---|---|---|
| `fusion_weights.png` / `.csv` | **1000 ep（终态）** | 坍塌后的分布（$\alpha$ ≈ 常数） |
| `fusion_weights_ep200.png` / `.csv` | **200 ep（早期）** | **动态融合真正生效**的分布 |
| `fusion_summary.md` / `fusion_summary_ep200.md` | 两版 | 对应的动态性统计表 |
| `fusion_final.png` / `.pdf` | 1000 ep | 参考图同款三联图（A 雷达 / B token 注意力 / C 热力图） |
| `fusion_final_ep200.png` / `.pdf` | **200 ep** | 同款三联图的**早期版本** —— 动态融合真正生效，Panel B 有信息量 |
| `alpha_trajectory.png` / `.pdf` | 多个 | 门控坍塌轨迹图（`plot_alpha_trajectory.py`） |

> 另：`run_1shot_probe.sh` 产出 `fusion_weights_1shot.{png,pdf,csv}` 与 `fusion_summary_1shot.md`（1-shot，见 §6.15）。

> ⚠️ **Panel B 在两版之间会「失效」**，这不是绘图 bug，而是结论本身：
> - ep1000 版：序列视图 α_seq ≈ 0.000001，被门控彻底关掉 ⇒ Panel B 的 token 注意力色带展示的是一个**死视图**；
> - ep200 版：α_seq ≈ 0.19~0.50，序列视图参与融合 ⇒ Panel B 才有意义。
>
> 因此论文/汇报中**主图建议用 `fusion_final_ep200.png`**，用 `fusion_final.png` 作为「训练到底会怎样」的对照图，
> 两者并排展示即为「动态融合 → 门控坍塌」的直接证据。
>
> 复现 ep200 三联图：
> ```bash
> python make_final_figure.py \
>   --weight_dir outputs/weights_ep200 \
>   --ckpt outputs/ckpt_snapshots/tox21_10shot_ep200.pkl \
>   --dataset tox21 --n_support 10 --n_show 4 \
>   --out outputs/figures/fusion_final_ep200.png
> ```

**两张图放在一起看，就是这个实验的核心结论**：

| | ep200（动态） | ep1000（坍塌） |
|---|---|---|
| α_结构 / α_元素 / α_序列（平均，Tox21） | 0.191 / 0.530 / 0.279 | 0.000007 / 0.999992 / 0.000001 |
| 小提琴图 | 三条都**宽且有长尾**（结构尾部到 0.56，元素到 1.00，序列到 0.97） | 退化成三条细线 |
| 热力图 | 三个视图在每个任务上都有真实权重（Tox21 三任务 0.19/0.50/0.31、0.20/0.53/0.26、0.18/0.56/0.26） | 一行 1.000，其余 0.000 |

### 6.9 复现命令

```bash
cd experiments/fusion_analysis

# 三个数据集一键跑（训练 → 采集 → 绘图）
bash run_all.sh 1000 10 0

# 多 seed（≥3 seed，显存感知调度；已存在的 npz 自动跳过）
bash run_seeds.sh 0 1 2
DATASETS="tox21 sider" bash run_seeds.sh 1 2      # 只跑小数据集
EPISODES=500 N_SUPPORT=1 bash run_seeds.sh       # 1-shot

# 单个数据集
python collect_fusion_weights.py --dataset tox21 --episodes 1000 --n_support 10 --seed 0

# 只采集（用已有模型权重，不训练）
python collect_fusion_weights.py --dataset tox21 --ckpt outputs/weights/tox21_10shot_seed0.pkl

# 1-shot 版本
bash run_all.sh 1000 1 0

# 绘图（可切英文标签）
python plot_fusion_weights.py --lang en --csv outputs/figures/fusion_weights.csv

# 参考图同款三联图（A 雷达 / B token 注意力 / C 热力图）
python make_final_figure.py --ckpt outputs/weights/tox21_10shot_seed0.pkl \
    --dataset tox21 --n_show 4 --out outputs/figures/fusion_final.png

# 统计汇总（论文表格）
python summarize_results.py --out outputs/figures/fusion_summary.md
```

### 6.10 论文图注（可直接使用）

> **Figure X. 三视图动态融合权重的分布。**
> (A) **逐任务视图偏好**。每个数据集一张雷达图，轴为该数据集的 meta-test 任务，
> 三条折线分别为结构 / 元素 / 序列视图在该任务上的**平均**融合权重 $\alpha$。
> 折线的形状差异说明不同任务对三类信息的依赖不同 —— 门控确实学到了**任务级**偏好。
> (B) **单分子视角**。每个分子一行：左侧为 SMILES token 色带，颜色深浅表示
> 序列视图在该 token 上接收到的注意力；右侧为该分子的三视图融合权重堆叠条
> （三段之和为 1）。分子按 $\alpha_{\text{seq}}$ 从大到小挑选。
> (C) **视图贡献热力图**。行为三视图，列为全部 meta-test 任务（按数据集分组），
> 单元格为该任务上的平均融合权重 $\alpha$，同时充当数值表格。
>
> 全部 $\alpha$ 均在模型的**真实推理路径**上采集（复刻 `MetaLearner.test_step`，
> 只把最后的 ROC-AUC 计算替换为读取 `KRGTS.encode_mol` 写出的 `last_view_alpha`），
> 因此与模型实际推理时的融合行为一致。图中数据集为 Tox21 / SIDER / MUV（10-shot）。

---

### 6.11 实验的工程保障：tmux 断网保护 + 断点续跑

长时间训练（1000 episode × 3 数据集）有两个现实风险：**SSH 断线**与**意外中断**。
两者都已处理。

#### (a) tmux：断网不中断

SSH 断线会杀掉前台进程。`tmux_run.sh` 把实验放进独立的 tmux 会话：

```bash
bash tmux_run.sh                                # 默认跑 run_all.sh
bash tmux_run.sh "bash run_seeds.sh 1 2"        # 跑任意命令
SESSION=exp2 bash tmux_run.sh "..."             # 指定会话名
ATTACH=0 bash tmux_run.sh "..."                 # 只启动，不进入
```

进去之后：`Ctrl-b` 然后 `d` 脱离（**任务继续跑**）、`tmux attach -t fusion` 回到现场、
`tmux ls` 列会话、`tmux kill-session -t fusion` 彻底结束。

不进去也能看进度：

```bash
bash tmux_status.sh
```

输出：tmux 会话 / 采集进程 / 各数据集当前 episode 与 loss / 里程碑快照 /
可续跑的状态文件 / 已产出的图 / 显存占用。

> **踩过的坑**：正在执行的 bash 脚本**不能原地修改**。bash 会记住自己读到文件里的
> 字节偏移，改动文件后它可能从错乱的位置继续执行。本次把 `finalize.sh` 与
> `run_muv_after.sh` 改过之后，都按"先按精确 PID 停掉 → 再用新脚本重新拉起"处理，
> 训练进程本身（持有 MAML 活状态）**不重启**。

#### (b) 断点续跑：从中断的 episode 接着跑

训练每 `--save_every` 个 episode 写两份文件到 `outputs/weights/`：

| 文件 | 内容 | 用途 |
|---|---|---|
| `{ds}_{n}shot_seed{k}.pkl` | 仅模型权重（15 MB） | 采集 / 画图 / token 注意力 |
| `{ds}_{n}shot_seed{k}.state.pkl` | **完整训练状态**（43 MB） | `--resume` 续跑 |

**关键点：只存模型权重是不够的。** 元训练里除了模型本身，还有

1. meta 优化器（`AdamW`，119 组参数的 `exp_avg` / `exp_avg_sq` / `step`），
2. 任务选择器 `TaskSelector_graph` 及其策略梯度优化器 `task_opt`，
3. 辅助任务选择器 `Auxiliary_Selector` 及其优化器 `auxiliary_opt`，
4. `MovingAVG` 的 `count` / `avg`（策略梯度的基线），
5. **随机数状态**（python / numpy / torch / cuda）。

缺任何一个，"续跑"都会退化成"重新训练"。`.state.pkl` 把上述五项**连同随机数状态**
一起存下来，因此续跑后的 episode 序列、任务采样、辅助任务采样
都与"不中断地跑完"**完全一致** —— 这是"精确续跑"而非"热启动"的区别。

存盘用 `os.replace` 原子替换，训练中途被杀不会留下半个损坏的文件。

**用法**：`run_all.sh` / `run_seeds.sh` / `run_muv_after.sh` **默认已带 `--resume 1`**，
断网后原样再执行一遍就会接着跑完：

```bash
python collect_fusion_weights.py --dataset tox21 --episodes 1000 --n_support 10 --resume 1
```

**实测**（CPU 上跑的 tox21，故意在 episode 2 中途杀掉）：

```
# 第一次运行被 kill，状态文件里留下的是最后一个"完成"的 episode
epoch = 1

# 再次运行同一条命令（--resume 1）
从训练状态续跑：已完成 1 / 2 个 episode，接着跑到 2
```

**单元测试**（不占 GPU，可随时跑）：`python test_resume.py`
逐项校验状态往返无损，其中随机数一条是**逐位比对**：

| 校验项 | 结果 |
|---|---|
| episode 计数恢复 | PASS |
| 模型权重恢复（147 个张量） | PASS |
| meta 优化器状态恢复（`exp_avg` / `exp_avg_sq` / `step`） | PASS |
| 任务选择器权重恢复 | PASS |
| 辅助任务选择器权重恢复 | PASS |
| `MovingAVG` 计数/均值恢复 | PASS |
| **随机数状态恢复（python / numpy / torch）** | PASS（`expected == actual`，逐位相同） |
| 仅命令行不同 → 允许续跑 | PASS |
| 实质超参不同 → 拒绝续跑 | PASS |

**超参一致性保护**：`.state.pkl` 里同时存了当时的全部超参。续跑时若与当前超参
不一致（换了 `view_align_w`、`n_support`、`second_order` 等），**直接报错**，
避免把两套不同配置的训练悄悄混进同一个模型：

```
训练状态 .../tox21_10shot_seed0.state.pkl 的超参与当前不一致，不能续跑：
  view_align_w: 存档=0.01 当前=0.5
（确实要换配置重训，请加 --force_train 1 或删掉该 .state.pkl）
```

> 踩过的坑：`explight.initialize_exp` 会把**整条命令行**塞进 `params.command`。
> 续跑时命令行必然不同（多了 `--resume 1`），若把它算进比对，
> **每一次续跑都会失败**。因此比对时排除 `command` / `exp_id` / `exp_name`
> 这三个非语义字段（后两个由 dataset/shot/seed 派生，而这三个字段本身已在比对列表里）。

> 注意：本次正在跑的两个任务（tox21 / sider）是**旧版代码**启动的，只写模型权重、
> 不写 `.state.pkl`；因此它们若被中断只能"热启动"（从模型权重重新开始，
> 优化器状态重置），而不是精确续跑。MUV 由 `run_muv_after.sh` 用**新版代码**启动，
> 具备精确续跑能力。后续实验一律用新版。

---

### 6.12 关键发现：门控在长训练下**饱和坍塌**（重要）

这是本实验最重要的产出，也是**必须写进论文**的一条。

#### (a) 现象

Tox21 跑满 1000 episode 后，融合权重**完全坍塌**到元素视图：

```
结构视图: 7.197e-06      元素视图: 0.999991      序列视图: 1.345e-06
```

- 3 个 meta-test 任务、每个 512 个分子，**逐分子**都如此；
- 逐分子标准差 ~1e-6 ⇒ 门控输出几乎是**常数**，模型在收敛点上**一点也不动态**；
- softmax 前 logits 的极差均值 = **19.47**，其中 **99.3%** 的样本 `max(α) = 1.0`
  ⇒ softmax 已经**饱和**。

也就是说，**当前实现下，创新点 I3（动态融合）在收敛点是失效的** —— 门控退化成
"只用一个视图"，而且从 α 的分布上看不出任何逐样本自适应。

**三个数据集都如此，但"胜出的视图"并不相同**（这是本实验最有意思的一点）：

| 数据集 | 1000-episode 的 α（结构/元素/序列） | 坍塌到哪个视图 | 坍塌发生在 |
|---|---|---|---|
| Tox21 | 0.000007 / **0.999992** / 0.000001 | 元素视图 | ep600 之后逐渐，ep1000 完全死 |
| SIDER | 0.0000001 / **0.996530** / 0.003470 | 元素视图 | ep200 前后，ep400 完全死 |
| MUV | 0.000000 / 0.000000 / **1.000000** | **序列视图** | **早于 ep200**（最早快照就已完全坍塌） |

**MUV 坍塌到的是序列视图** —— 也就是说，在 MUV 上，门控最终认定"化学语言层面的
子串模式"才是最有用的信息，这与 FGHS 论文"未来工作"里对序列视图的猜想方向一致；
但它同时又说明：**门控并没有"动态融合"，而是"动态地挑一个视图然后锁死"**。
换句话说，坍塌现象本身是**系统性的**（三个数据集都发生），
而胜出视图的**数据集依赖性**恰恰说明 —— 如果不坍塌，本来确实会有值得学到的
数据集级差异。这给"如何防止坍塌"这个下一步问题提供了明确动机。

#### (b) 坍塌轨迹（用里程碑 checkpoint 逐个复测）

每个 checkpoint 上重跑一次真实推理，逐分子采集 α（64 个分子 / task）：

| 数据集 | checkpoint | α_结构 | α_元素 | α_序列 | 逐分子 std（结构/元素/序列） | $H(\bar\alpha)$ | 逐分子熵 均±std |
|---|---|---:|---:|---:|---|---:|---:|
| Tox21 | ep200 | 0.203 | 0.424 | 0.373 | 5.0e-2 / 9.6e-2 / **1.4e-1** | **1.055** | **1.008 ± 0.170** |
| Tox21 | ep400 | 0.292 | 0.526 | 0.182 | 2.6e-2 / 1.0e-1 / 8.0e-2 | 1.007 | 0.979 ± 0.085 |
| Tox21 | ep600 | 0.040 | 0.927 | 0.032 | 1.1e-1 / 2.0e-1 / 8.7e-2 | 0.310 | 0.132 ± 0.347 |
| Tox21 | ep800 | 0.006 | 0.989 | 0.005 | 2.7e-2 / 5.5e-2 / 2.9e-2 | 0.068 | 0.032 ± 0.146 |
| Tox21 | ep1000 | 0.000 | 1.000 | 0.000 | 7.5e-7 / 1.1e-6 / 3.2e-7 | 0.000 | 0.000 ± 0.000 |
| SIDER | ep200 | 0.040 | 0.926 | 0.034 | 4.0e-2 / 7.3e-2 / 3.3e-2 | 0.316 | 0.281 ± **0.205** |
| SIDER | ep400 | 0.000 | 1.000 | 0.000 | 2.7e-7 / 4.4e-7 / 1.6e-7 | 0.000 | 0.000 ± 0.000 |
| SIDER | ep600 | 0.000 | 1.000 | 0.000 | 4.7e-7 / 7.6e-7 / 2.9e-7 | 0.000 | 0.000 ± 0.000 |
| MUV | ep200 | 0.000 | 0.000 | **1.000** | 1.8e-11 / 6.0e-14 / 0 | 0.000 | 0.000 ± 0.000 |
| MUV | ep400 | 0.000 | 0.000 | **1.000** | 2.5e-12 / 3.9e-13 / 0 | 0.000 | 0.000 ± 0.000 |
| MUV | ep600 | 0.000 | 0.000 | **1.000** | 1.2e-11 / 1.0e-11 / 0 | 0.000 | 0.000 ± 0.000 |

复现：`python measure_alpha_trajectory.py --dataset <ds> --cuda 0 --json_out ...`
绘图：`python plot_alpha_trajectory.py --json outputs/trajectory/*_traj.json`

两点值得注意：

1. **坍塌速度因数据集而异**：Tox21 是**渐进**漂移（ep200 三视图均衡 → ep1000 全塌），
   SIDER 则**很快就锁定**（ep200 已 92.6% 押在元素视图，ep400 完全死亡），
   **MUV 最早**（最早的 ep200 快照就已经 100% 押在序列视图上）。
   三个数据集最终都收敛到**某一个**视图 ⇒ 这不是数据集特例，而是门控实现的
   **系统性行为**；但**胜出的视图因数据集而异**（Tox21/SIDER → 元素，MUV → 序列）。
2. **视图偏好会在训练中翻转**：
   - **SIDER**：短训练（5 ep）时是 **99% 序列视图主导**（α = 0.22 / 0.31 / 0.47），
     到 ep200 变成**元素视图主导**，到 ep400 完全坍塌 ⇒ **确实翻转了**；
   - **MUV**：短训练（5 ep）时是**结构/序列双峰**（0.47 / 0.17 / 0.37，
     主导占比 0.475 / 0.000 / 0.525），到 ep200 变成 **100% 序列视图**
     ⇒ 没有换赢家，但**结构视图被淘汰**、元素视图始终没进来。

   说明早期门控处在"探索"状态（z_seq 尚未训练好、范数最大，容易被选中），
   之后才逐渐锁定到某个视图。
   —— 这与 §2.1 的观察一致：**序列视图的嵌入范数最大（17.1）却最先被放弃**
   （Tox21 / SIDER 上）；**MUV 是唯一把序列视图留到最后的**，也正是它最"该"留住的
   （FGHS 论文对 MUV 的子串模式预言）。
3. **"动态"有两种形态要分开说**：SIDER ep200 时 argmax 已经是元素视图（占比 1.000），
   但逐分子熵 std 仍有 **0.205** ⇒ 权重仍在随分子变化，只是"变化的都是元素视图的份额"。
   所以论文里不能只看 argmax 占比，要同时报**逐分子熵的标准差**。

**这张表把结论从"负面"翻成了"正面且更有分量"**：

- **Tox21 ep200 时动态融合是真实存在的** —— 三视图都被用（0.19 / 0.53 / 0.28），
  $H(\bar\alpha)=1.009$ 接近理论上限 1.099，逐分子熵 std 高达 **0.222**
  ⇒ 权重确实随分子变化，是真正的逐样本自适应；
- 但它**随训练持续漂移**（ep400 序列视图开始退场 → ep600 元素视图独占 →
  ep800 接近饱和），在 ep800→ep1000 之间彻底坍塌。

> ⚠️ **口径说明**：上表是**轨迹测量**（每个 checkpoint 抽 64 个分子/task），
> 用来比较"随训练怎么变"；§6.4 那张表是**全量采集**（Tox21 1536 / SIDER 3072 / MUV 2560 个分子），
> 用来报最终数字。同一个 ep200 checkpoint，两种口径下 Tox21 的
> $H(\bar\alpha)$ 是 1.055 vs 1.009、逐分子熵 std 是 0.170 vs 0.222 —— 差异来自抽样，
> **结论一致**。论文里的统计数字应以 §6.4 的全量口径为准。

#### (c) 机制

1. **softmax 饱和 + 梯度锁死（主因）**
   门控是 `Linear(900→300) → ReLU → Dropout → Linear(300→3) → softmax`，
   **没有任何约束 logits 幅度的项**。分类损失一旦发现"多押一个视图"更划算，
   就会把对应 logit 推高；softmax 饱和后，另外两个视图的权重 → 0，
   它们在融合路径上**再也拿不到梯度**（`z = Σ αᵢ·zᵢ`），于是形成不可逆的
   winner-take-all。实测 logits 均值：结构 −5.44 / 元素 **+12.33** / 序列 −7.14。
2. **门控第一层大面积失活**
   300 个隐单元里只有 **41** 个激活率 > 0.5，平均激活率 0.14 —— ReLU 之后
   几乎只剩"选元素视图"这一条通路。
3. **随机 `fusion_layer`（上游 FGHS 就有，见下）** —— 给门控的输入 z_cat
   叠加了每次前向都变的噪声，使"恒定输出"比"样本相关输出"更稳，进一步助推坍塌。

#### (d) 附带发现：上游 FGHS 的 `fusion_layer` 是**每次前向随机重建**的

`models/base_encoder.py:409`（上游 FGHS 仓库同位置同样有）：

```python
fusion_layer = torch.nn.Linear(combined_rep.size(-1), self.emb_dim).to(combined_rep.device)
fused_rep = fusion_layer(combined_rep)
```

这行写在了 `forward` **内部**，因此：

- 它**不在 `named_parameters()` 里**（实测：18 个参数，无一含 `fusion`）
  ⇒ **永远不会被优化器更新**；
- 它**每次前向都重新随机初始化** ⇒ 图编码器输出每次都不同。

**实测证据**（`GNN_Encoder` eval 模式、dropout 已关、同一个输入连续两次前向）：

```
两次前向是否相同: ★ 不相同 ★
max|diff| = 0.171252    输出范数 = 0.621869     （相对扰动 ≈ 28%）
含 "fusion" 的注册参数: ★ 没有 ★
```

后果：① 图表示每次被随机旋转，梯度信噪比显著下降；
② **eval 模式下模型输出不可复现**（同一个分子两次推理结果不同），评测多出一层方差；
③ 这是**上游 FGHS 就有**的问题，因此论文报告的 FGHS 数字同样带这个缺陷。

> 与 (a) 的因果关系要谨慎表述：**坍塌的主因是 softmax 饱和 + 梯度锁死**（轨迹平滑，
> 是缓慢漂移而非突变）；随机 `fusion_layer` 是**加剧因素**，不是唯一原因。
> 要严格区分二者，需要做"修掉 `fusion_layer` 后重训"的对照实验（见 §7 的 E6）。

#### (e) 对论文的意义与建议

这个结果**不是**要藏起来的负面结果，而是工作二里一个有分量、区别于三大创新点的
**独立贡献点**：

1. **正面证据用 ep200–ep400 的分布**：
   此时三视图权重都在用、逐分子标准差 0.08–0.17，是"动态融合确实在按样本自适应"的
   直接证据（比任何数值表格都有说服力）。
2. **把饱和问题讲清楚**：
   "常见的 softmax 门控在长训练下会退化为 one-hot"是一个**可复现、可诊断、有曲线**的现象，
   配上坍塌轨迹图，是很多论文不会有的深度。
3. **给出解法**：这是下一步工作的明确抓手 ——
   - 对 α 加**熵正则**（`−λ·H(α)`），鼓励三个视图都被用；
   - 给门控 logits 加**温度**或**权重衰减**，限制幅值增长；
   - 加**负载均衡项**（例如让各视图的平均 α 接近 1/3），直接防止 one-hot；
   - 或者用**直通估计 / top-k 门控**保证每个视图都有非零梯度。
4. **务必核对论文口径**：本项目已修复的"双重嵌入"问题叠加这条 `fusion_layer` 问题，
   意味着 E0（基线）必须**同时**说明修没修，否则消融结论无法归因。

> ⚠️ **当前口径**：§6.4 的统计表目前是 1000-episode 终态（已坍塌），
> **不能**用来证明"动态融合有效"。论文里应同时给**早期 checkpoint（ep200）**与
> **终态（ep1000）**两组数字，并在图注里写明坍塌现象。

---

### 6.13 单视图消融：门控到底**选对了没有**？（回答"为什么某视图独占"）

前面 §6.12 说清了"怎么坍塌的"，但还剩一个关键问题没答：
**坍塌到某个视图，是那个视图真的最有信息量，还是优化过程中的偶然？**

为此新增实验 `experiments/fusion_analysis/eval_per_view.py`：
把门控**强制**成 one-hot（α = e_结构 / e_元素 / e_序列），再跑一遍完整的
meta-test 评测（`MetaLearner.test_step`：同样的 MAML test-time adaptation、
辅助任务采样、ROC-AUC）。四个模式**共用同一组随机种子**（任务采样、
support/query 采样、dropout），所以是**配对比较**，差异只来自"用了哪个视图"。

> ⚠️ **评测协议说明（必要偏离）**：仓库默认的 query 集按原始比例抽 16 个分子。
> MUV 正样本率只有 0.2%，16 个 query 里几乎必然没有正样本 ⇒ `roc_auc_score`
> 直接抛 "Only one class present"，**AUC 根本算不出来**。
> 因此本实验把 query 改成**类别平衡**（正负各抽固定数量，正样本数取全数据集最小可用量
> 以保证各任务等长）。**绝对数值不能与仓库默认协议直接对比，但四个模式之间的相对差异是有效的。**

**结果（3 个 seed 的均值±std，meta-test AUROC）：**

| 数据集 | checkpoint | native（门控自己选） | 结构视图单独用 | 元素视图单独用 | 序列视图单独用 |
|---|---|---:|---:|---:|---:|
| Tox21 | ep200 | 0.835 ± 0.023 | 0.836 ± 0.014 | **0.850 ± 0.015** | 0.820 ± 0.016 |
| Tox21 | ep1000 | **0.825 ± 0.015** | 0.817 ± 0.025 | 0.821 ± 0.012 | 0.806 ± 0.031 |
| SIDER | ep200 | 0.833 ± 0.017 | 0.829 ± 0.023 | **0.835 ± 0.020** | 0.816 ± 0.010 |
| SIDER | ep1000 | 0.804 ± 0.031 | **0.831 ± 0.026** | 0.800 ± 0.030 | 0.813 ± 0.016 |
| MUV | ep200 | 0.595 ± 0.014 | 0.529 ± 0.005 | 0.410 ± 0.019 | **0.604 ± 0.013** |
| MUV | ep1000 | 0.528 ± 0.012 | 0.516 ± 0.005 | **0.548 ± 0.042** | 0.523 ± 0.011 |

**这组数字回答了三个问题：**

1. **门控的"赢家"不是随机的 —— 它确实挑到了当时最好的那个视图。**
   Tox21 ep200：元素视图单独用最好（0.850），而门控最终也坍塌到元素视图；
   SIDER ep200：元素视图最好（0.835），门控也坍塌到元素视图；
   MUV ep200：**序列视图**最好（0.604），门控也坍塌到序列视图，
   而元素视图在 MUV 上甚至是**反向的**（0.410，低于随机）。
   ⇒ 坍塌的"胜出视图"与"性能最优视图"**一致**，说明门控的判别本身是有效的。

2. **但"锁死"本身是有代价的。** 从 ep200 到 ep1000，native AUROC 在
   **三个数据集上全部下降**：Tox21 0.835→0.825、SIDER 0.833→0.804、
   **MUV 0.595→0.528（掉到随机水平）**。
   而 SIDER ep1000 的**结构视图单独用有 0.831**，比坍塌后的 native（0.804）**还高 0.027**
   ⇒ 在 SIDER 上，"锁死在元素视图"这一决策**恰好锁错了视图**（虽然它在 ep200 时是对的，
   但训练过程中视图间的相对优劣发生了变化，门控却已经无法回头）。
   ⇒ **问题不在"选谁"，而在"选定后不许换"**。

3. **MUV 上真正的问题不是门控，而是任务本身学不动。**
   ep200 时 MUV 的最佳单视图只有 0.604，且元素视图 0.410 低于随机；
   ep1000 时所有模式都在 0.52 附近（≈随机）⇒ **MUV 上模型基本没有判别能力**，
   在这种前提下讨论"哪个视图赢了"意义有限 —— 谁都差不多，序列视图只是先跑赢。

**结论（写进论文的建议表述）：**

> 三视图门控在训练早期能正确识别出信息量最高的视图（与单视图消融一致），
> 但由于缺少正则约束，一旦 softmax 饱和就会**锁死**该视图、其余视图梯度归零，
> 训练随即停滞（loss 平台期），并在长训练后**损失掉若干 AUROC**。
> 因此问题的本质是"**门控过度自信且不可逆**"，而非"门控选错了视图"。
> 解法（E7）：熵正则 + logits 幅值约束 + 负载均衡，让 α 保持非退化分布。

---

### 6.14 三个数据集的**任务难度差异**（解释为什么赢家视图不同）

用仓库自己的 CSV 统计每个 task 的正负样本量（`data/{ds}/{ds}.csv`）：

| 数据集 | task 数 | 每 task 正样本数（min / 中位 / max） | 正样本率 | MAML 采样时的 support 正样本占比 |
|---|---:|---|---:|---|
| Tox21 | 12 | 186 / 361 / 942 | 3.5%–12.8% | 10 / 361 ≈ 2.8% |
| SIDER | 27 | 22 / 946 / 1318 | 1.5%–80.6% | 10 / 946 ≈ 1.1% |
| **MUV** | 17 | **24 / 29 / 30** | **0.16%–0.21%** | **10 / 29 ≈ 34%** |

三个数据集的关键差别：

- **MUV 的正样本池极小**：每个 target 只有 ~29 个正样本，而 `dataset/sampler.py`
  的**类别平衡**采样会从正样本里抽 `n_support = 10` 个 ⇒
  **每个任务的 support 集里 1/3 的正样本是"全数据集里仅有的那 29 个中的 10 个"**。
  内循环在 10 个几乎固定的正样本上适配，query 集里只剩 ~19 个正样本
  ⇒ 任务近乎不可学，梯度信号极弱、且极易被少数几个分子主导。
  这就是 MUV 训练 loss 在 ep200 后就停在 0.23 平台、最终 AUC≈随机的原因。
- **SIDER 的 task 之间极不均衡**：多数 task 正样本率 50%–80%（好学），
  但也有 "Product issues" 只有 22 个正样本（1.5%）。
  元素视图（元素/官能团级的粗粒度语义）在这种"分子化学组成决定副作用类型"的
  任务上先跑赢 ⇒ SIDER 坍塌到元素视图。
- **Tox21 最"正常"**：正负比例适中（3.5%–12.8%），三视图在 ep200 时相对均衡
  （0.19/0.53/0.28），最晚（ep600 起）才漂移、ep1000 才彻底死。

> ⚠️ **MUV 上"正样本被反复用"这件事，论文必须声明**：
> 10-shot 配 29 个正样本的池子，实质上等价于"用 1/3 的正样本训练"，
> 与 Tox21/SIDER 的 10-shot 不是同一性质的任务。1-shot 下这个比例变成 ~3.4%，
> 结论可能不同 ⇒ **1-shot 已补跑**（`run_1shot_probe.sh`）：三个数据集反而**全部坍塌到元素视图**，
> MUV 的赢家视图由 10-shot 的序列视图翻转为元素视图（见 §6.15）。

**另外发现的两个实现层问题（不影响本次结论，但会影响主实验）：**

1. **MUV 上仓库默认评测协议算不出 AUC**（query 抽 16 个几乎全是负样本）。
   主实验若沿用默认协议，MUV 的 AUC 要么直接报错、要么是无意义的值。
   ⇒ 建议在主实验里改用**类别平衡 query** 或固定正样本比例的采样（T21）。
2. **元素视图的官能团词表有索引冲突**：`dataset/element_view_utils.py` 的
   `ELEMENT_KG` 把 `"S"` 映射到 `"Thiol"` 和 `"Sulfonyl"`，但这两个词**不在 `group2idx` 里**，
   `group2idx.get(group, len(group2idx))` 会让**两者都落到同一个 index 7**
   ⇒ 巯基与砜基在元素视图里**完全无法区分**。
   影响面：含硫分子占比 Tox21 16.8% / SIDER 21.8% / **MUV 45.8%**（MUV 受影响最大）。
   另外 `element2idx` 只覆盖 10 种元素，超出词表的原子（如 Si、Se、Na）会被
   **静默丢弃**（实测影响很小：Tox21 0.21% 原子 / SIDER 0.35% / MUV 0.00%）。

---

### 6.15 1-shot 探针：坍塌在 1-shot 下同样发生，且门控**锁错了视图**（重要）

`run_1shot_probe.sh`（`N_SUPPORT=1`，其余与 10-shot 一致：1000 ep、seed0、`max_molecules_per_task=512`、`--resume 1`）
于 2026-12-16 23:32 完成 3 个数据集的采集，23:50 完成 per-view diag（3 个评测 seed）与 1-shot 图/统计表。

**融合权重统计（`outputs/weights_1shot/` → `outputs/figures/fusion_summary_1shot.md`）：**

| 数据集 | shot | 任务数 | 分子数 | α_结构 / α_元素 / α_序列 | $H(\bar\alpha)$ | 逐分子熵 均±std | argmax 主导占比（结构/元素/序列） |
|---|---:|---:|---:|---|---:|---:|---|
| Tox21 | 1 | 3 | 1536 | 0.000 / 1.000 / 0.000 | 0.000 | 0.000 ± 0.000 | 0.00 / 1.00 / 0.00 |
| SIDER | 1 | 6 | 3072 | 0.000 / 1.000 / 0.000 | 0.000 | 0.000 ± 0.000 | 0.00 / 1.00 / 0.00 |
| MUV | 1 | 5 | 2560 | 0.000 / 1.000 / 0.000 | 0.000 | 0.000 ± 0.000 | 0.00 / 1.00 / 0.00 |

与 10-shot 终态（§6.12）对比：Tox21/SIDER 10-shot 坍塌到元素视图（SIDER 仍有 α_seq≈0.003），**MUV 10-shot 坍塌到序列视图**；
1-shot 下**三个数据集全部完全坍塌到元素视图**（α_element 严格为 1.000，逐分子熵 0 ± 0）。
⇒ 坍塌与 shot 数无关（1-shot 更彻底），但 MUV 的赢家视图由 **序列 → 元素** 发生翻转。

**单视图 one-hot 消融（1-shot，3 个评测 seed，`outputs/diag/*_1shot_perview_seed*.json`）：**

| 数据集 | native（门控自己选） | 结构视图单独用 | 元素视图单独用 | 序列视图单独用 |
|---|---:|---:|---:|---:|
| Tox21 | 0.800 ± 0.030 | **0.848 ± 0.003** | 0.789 ± 0.046 | 0.843 ± 0.002 |
| SIDER | 0.827 ± 0.004 | **0.859 ± 0.007** | 0.828 ± 0.005 | 0.858 ± 0.008 |
| MUV | 0.418 ± 0.016 | 0.434 ± 0.020 | 0.471 ± 0.043 | **0.536 ± 0.024** |

**关键结论（与 10-shot 的 §6.13 对照，必须写进论文）：**

1. **1-shot 下门控"锁错了视图"**：门控在三个数据集上都坍塌到元素视图，但元素视图在单视图消融里**三个数据集上都不是最好的**
   （Tox21：结构 0.848 / 序列 0.843 > 元素 0.789；SIDER：结构 0.859 / 序列 0.858 > 元素 0.828；
   MUV：序列 0.536 > 元素 0.471）。而 10-shot 下门控赢家至少在 ep200 时就是当时最佳单视图（§6.13）。
   ⇒ 门控塌到哪个视图是 softmax 饱和动力学的结果，**不是可靠的视图选择机制**。
2. **native 全部明显低于最佳单视图**：Tox21 0.800 vs 0.848、SIDER 0.827 vs 0.859、MUV 0.418 vs 0.536，
   差距 **0.048 / 0.032 / 0.118**（10-shot 终态对应差距为 0 / 0.027 / 0.020）⇒ 1-shot 下坍塌的代价更大。
3. **MUV 上"序列最有用"的判断更稳了**：1-shot 时 support 正样本占比仅 ~3.4%（§6.14），
   序列视图 0.536 显著高于其余三视图，但门控仍塌到元素视图 —— 再次印证"门控看不到谁真的有用"。
4. **1-shot 下三个数据集的元素视图都在 0.79–0.83，而序列视图在三个数据集上都是前二**（Tox21/SIDER 的 1-shot
   最佳是结构视图，序列仅差 0.005/0.001）⇒ 序列视图的价值在 1-shot 下比 10-shot 更突出，但门控压死了它。

> ⚠️ 口径：1-shot 的 per-view 与 10-shot 一样使用**类别平衡 query**、`n_query=64`，且是同一 seed0 checkpoint 的 3 个评测种子。
> 1-shot 与 10-shot 的绝对 AUROC 不能直接互比（support 数不同），只比较同一 setting 内的四个模式。
> 目前 `outputs/diag/per_view_summary.md` 只汇总了 10-shot，1-shot 行待合并。

---

### 6.16 门控防坍塌改进（2026-12-18）：从"记录现象"到"动手修复"

§6.12 只记录了坍塌现象并给出候选解法；本节记录**已落地的代码改动**与**对照实验设计**。
用户已明确允许改动主模型代码，因此这次不再是"只记录不修改"。

#### (a) 文献调研结论（对标 modality / expert collapse）

检索 ACL/ICLR/CVPR/NeurIPS 2025–2026 后，筛选出与"三视图 softmax 门控饱和"最对口的方案：

| 方法 | 出处 | 核心思想 |
|---|---|---|
| 熵正则 + 温度系数 | ACL 2026 Findings（三路特征混合）；ERMF | 带温度 softmax + 对 α 加熵奖励；**先让强视图收敛，中后期再开正则当"刹车"** |
| 负载均衡辅助损失 | Switch Transformer / GShard；Loss-Free Balancing（ICLR 2025, arXiv:2408.15664） | 惩罚各视图平均使用率偏离均匀 |
| 视图随机丢弃 | ACL 2026 Findings *Not All Modalities at Once* | 训练期随机屏蔽视图，逼弱视图学信号 |
| 梯度调制 | OGM-GE（CVPR 2022 Oral）；PaSE（AAAI 2026 Shapley） | 按收敛速度调梯度，主导视图"等"弱视图 |

**关键共识**：熵/均衡正则**不能一开始开**，否则主任务学不好 —— 这正是 warmup 调度的依据，
也解释了"ep200 三视图都在用、ep1000 反而全坍塌"的现象（后期没有刹车）。

#### (b) 代码改动（新增参数全部默认=旧行为，消融可直接开关）

| 文件 | 改动 |
|---|---|
| `args_parser.py` | 新增 `gate_temperature=1.0` / `gate_entropy_w=0` / `gate_balance_w=0` / `gate_view_drop=0` / `gate_warmup_ratio=0` |
| `models/model.py::TriViewFusion` | 温度 softmax；训练期视图丢弃（`model.eval()` 采集时不触发，故实验数据不受污染）；暴露 `gate_entropy` / `gate_balance` 供 loss 读取 |
| `meta_learner.py` | `train_step` 按 warmup 把正则注入总损失；`update_inner` 多返回第 5 个量 `gate_reg` |
| `experiments/fusion_analysis/fusion_common.py`、`collect_fusion_weights.py` | 采集脚本透传门控参数与真实 episode 数（warmup 用） |

**设计要点**：正则只约束 **batch 平均使用率**（熵 + 均衡），不强行拉平每个分子，
保留"逐样本动态融合"这一核心卖点（T16 的原始诉求）。
**冒烟验证**（2 episode）：α 归一、正则带梯度、训练路径无报错——但 2 步不证明防坍塌效果。

#### (c) 实验设计：基线 vs 改进，各两类图

- **两类图**=1-shot 一类 + 10-shot 一类，每类图含 Tox21/SIDER/MUV 三数据集；图名不带 episode 数。
- **基线**=`gate_*` 全 0（等价原模型）；**改进**=`--gate_temperature 2 --gate_entropy_w 0.01 --gate_balance_w 0.05 --gate_view_drop 0.1 --gate_warmup_ratio 0.5`。
- 统一 **seed0 / 200 episodes**（用户为省时的设定），3 数据集 × 2 shot = 6 配置/版本。
- 对照指标（逐分子熵、主导视图占比、平均权重熵）由 `compare_gate.py` 汇总成
  `outputs/figures/gate_collapse_comparison.md`。
- 执行脚本 `run_improved_chain.sh`：**串行**（此前并行采集触发过 CUDA OOM），
  先等基线采集结束 → 补跑 10-shot 的 tox21/sider → 出基线两类图 → 跑改进 6 配置 → 出改进两类图 + 对比表。

#### (d) 实验结果（2026-12-19 完成）

全部产出在 `experiments/fusion_analysis/outputs/figures/`：
`gated_fusion_{1shot,10shot}.png`（基线）、`gated_fusion_{1shot,10shot}_improved.png`（改进）、
`gated_fusion_1shot_tuned.png`（调参）、`gate_collapse_comparison.md`（对照表）。

**坍塌指标对比（逐分子熵，最大 ln3≈1.099）**：

| 配置 | 基线 | 改进 | tuned |
|---|---|---|---|
| 10-shot tox21 | 1.064 | 1.085 | — |
| 10-shot sider | 0.000 | **1.082** | — |
| 10-shot muv | 0.000 | **0.633** | — |
| 1-shot tox21 | 0.000 | 0.000 | **1.031** |
| 1-shot sider | 0.152 | **0.840** | — |
| 1-shot muv | 0.000 | 0.000 | **0.365** |

**结论**：
- 原改进参数（temp2 / ent0.01 / bal0.05 / drop0.1 / warmup0.5）对 **sider（两种 shot）和 10-shot muv/tox21** 有效；
- 但 1-shot 的 tox21/muv 仍完全坍塌——诊断是 warmup=0.5 太晚（前 100 ep 无正则，1-shot 在 support=1 的极端梯度下早已锁死）；
- **调参版**（warmup 0.1 / ent 0.05 / bal 0.1）把 1-shot tox21 熵从 0 拉到 **1.031**、muv 从 0 拉到 **0.365**（主导占比 0.400，三视图都在用）——证明"更早、更强"的正则能救回 1-shot。

**插曲**：sider 10-shot 初跑在采集阶段 CUDA OOM（`fusion_common.py:325`，即 T15 记录的 bug），
训练权重已存；后用 `--ckpt` 只采集（`max_molecules_per_task=128`）补采成功，10-shot 两版图现已三数据集齐全。

> **补充修复（2026-12-19 16:07 启动）**：针对 1-shot 的两个遗留问题——
> (1) muv tuned 版 T3–T5 元素视图权重恒为 0（softmax 饱和后 α=0，熵正则对该视图梯度也为 0，
>     正则救不回来）；(2) tuned 图缺 sider（当时只重跑了 tox21/muv）。
> 解法：新增 `gate_alpha_floor` 参数——`alpha = (1-3f)·alpha + f`（默认 0，f<1/3，和为 1），
> 给每视图设权重下限，保证非零且保留逐样本相对差异。最终 1-shot 三数据集用统一参数重跑
> （temp2/ent0.05/bal0.1/drop0.1/warmup0.1/**floor0.1**，`rerun_1shot_final.sh`），
> 覆盖 `weights_1shot_tuned` 与 `gated_fusion_1shot_tuned.png`。
>
> **最终结果（2026-12-19 18:08 完成）**：
> - muv 逐任务元素视图权重：T12 0.568 / T13 0.441 / **T14 0.407 / T15 0.528 / T16 0.565**
>   —— 原 T3–T5（T14–T16）为 0 的问题已解决，全部 ≥ 0.1；逐分子熵 0.759。
> - `gated_fusion_1shot_tuned.png` 现含三数据集齐全（tox21/sider/muv）。
> - 三数据集 tuned 逐分子熵：tox21 **1.074**、sider **1.073**、muv **0.759**（基线分别 0/0.152/0）。
> - 三视图平均权重：tox21 0.288/0.400/0.312、sider 0.311/0.360/0.329、muv 0.158/0.502/0.340。
>
> **最终选定的两张实验图（用户 2026-12-19 确认）**：
> - `outputs/figures/tri_view_fusion_weights/gated_fusion_1shot_tuned.png`（1-shot，tuned+floor 参数）
> - `outputs/figures/tri_view_fusion_weights/gated_fusion_10shot_improved.png`（10-shot，原改进参数）
>
> 2026-12-19 清理后：仅保留这两张图及其权重（`weights_1shot_tuned/` 与
> `weights_10shot_improved/`，各含 3 数据集的 npz/pkl/state.pkl/summary.json），
> 图统一放在 `outputs/figures/tri_view_fusion_weights/`（含 .png/.pdf/.csv）；
> 其余旧图（1000ep 基线/ep200/轨迹）、旧权重、ckpt 快照、diag、smoke_test 等已删除。代码未动。
>
> 两张图均三数据集齐全（tox21/sider/muv）。**口径差异**：1-shot 用
> `temp2/ent0.05/bal0.1/drop0.1/warmup0.1/floor0.1`，10-shot 用
> `temp2/ent0.01/bal0.05/drop0.1/warmup0.5/floor0`——论文图注需说明两组用了不同的
> 防坍塌配置（针对各自 shot 的坍塌速度分别调参），或后续统一重跑。

---

## 7. 建议的实验矩阵（主实验）

| 编号 | 配置 | 目的 |
|---|---|---|
| **E0** | `--use_seq_view 0 --use_view_align 0` | **修复后的 FGHS 基线**（注意：≠ 论文 FGHS 行，见 §3.5 与风险 1） |
| **E0b** | E0 + 关闭双重嵌入修复 | 复现**论文中**的 FGHS（原子/手性特征失效版），用于量化修复的影响 |
| E1 | `--use_seq_view 1 --use_view_align 0` | 单独验证序列视图 + 动态融合的增益 |
| E2 | `--use_seq_view 1 --use_view_align 1` | 完整模型 |
| E3 | `--use_seq_view 0 --use_view_align 1` | 验证对齐项在双视图下是否仍有帮助 |
| E4 | 固定 `α`（不门控）vs 门控 | 单独验证动态融合的增益 |
| E5 | `--view_align_w ∈ {0, 0.001, 0.01, 0.1, 1.0}` | 对齐损失权重敏感性 |
| **E6** | 修掉 `fusion_layer` 的随机重建（注册到 `__init__`）后重训 | 量化上游 FGHS 这个缺陷的影响（见 §6.12(d)） |
| **E7** | 对 α 加**熵正则**（`−λ·H(α)`，λ ∈ {0, 0.01, 0.1, 0.5}） | 验证能否阻止门控饱和坍塌（§6.12(e) 的解法）。**已实现并接入实验链，见 §6.16**：`gate_entropy_w` + 温度 + 均衡 + 视图丢弃 + warmup，当前对照用 0.01/2.0/0.05/0.1/0.5 |
| **E8** | 训练长度 ∈ {100, 200, 400, 1000} | 给出"动态性随训练衰减"的完整曲线，作为论文的一节 |

> E0 / E0b 是**关键**：必须先确认本项目能复现（或明确解释无法复现）论文的 FGHS 数字，否则后续增益无法归因。E0b 需要先实现 T5b 的开关。
>
> **E6–E8 是 §6.12 坍塌发现直接引出的**，建议优先级仅次于 E0：没有它们，
> "动态融合"这条创新点在收敛点上无法自证。

---

## 8. 待办事项（TODO）与风险

### 待办

| 编号 | 优先级 | 事项 | 位置 |
|---|---|---|---|
| **T0** | ✅ **已修复** | **二阶梯度与融合 SDPA 算子不兼容**：`need_weights=False` → `True`（已应用并实测通过，详见 §2.1(f)） | `models/model.py:34-46` |
| **T1** | 🔴 高 | **模型改名**，避免与 FGHS 论文中的基线 `KRGTS` 冲突。建议 `FGHS-MV` / `KRGTS+` / `TriVG-FS` | `models/model.py:170`、`models/__init__.py:2`、README |
| **T2** | ✅ **已处理** | **死参数已删除**：`use_fp_view` / `fp_dim` / `fp_proj_dim` / `fp_drop` / `xattn_heads` / `xattn_layers` 六个「指纹视图+交叉注意力」参数全仓无引用，已从 `args_parser.py` 移除（全仓 grep 无残留） | `args_parser.py` |
| **T3** | ✅ **已完成** | **融合权重可视化**：`self.last_view_alpha` 的消费方已在 `experiments/fusion_analysis/` 中实现（逐分子采集 → 雷达/小提琴/热力三联图 + CSV 表格视图 + **参考图同款三联图** A 雷达 / B token 注意力 / C 热力），详见 §6 | `experiments/fusion_analysis/` |
| **T4** | 🟡 中 | **补 `data/pcba.csv`**（128 任务），否则 PCBA 配置不可用 | `data/` |
| **T5** | 🔴 高 | **跑通 E0 / E0b 两组基线**：E0 = 修复后的 FGHS，E0b = 论文中的 FGHS（特征失效版）。二者差距即"修复的价值"，需分别报告 | 实验 |
| **T5b** | 🔴 高 | **为双重嵌入修复加开关**（如 `--fix_double_embedding {0,1}`），以便在实验中直接量化"修复前 vs 修复后"的 ROC-AUC 差距，作为工作二的独立论点 | `models/base_encoder.py:398-403` |
| **T6** | 🔴 高 | **完成正式实验**：Tox21 / SIDER / MUV × {1-shot, 10-shot} × ≥3 seed，报告均值±标准差。**当前状态（2026-12-18 16:14 更新）**：主实验队列已按用户要求手动停止（性能不再提升）。已完成 tox21 1-shot（best=0.86003）与 tox21 10-shot（best=0.85077）；sider 1-shot 在 ep1971/2000 处停止（日志 best=0.84788，无正式结果文件）；sider 10-shot、muv 1-shot、muv 10-shot 未跑。多 seed 全部未做。详见 §5 队列表 | 实验 |
| **T7** | 🟡 中 | **完成消融实验**（E1–E5） | 实验 |
| **T8** | 🟡 中 | **重写 README**：标题、方法概述、新增参数表、数据集表、复现命令、结果表 | `README.md` |
| **T9** | 🟢 低 | **裁剪 embedding 表**：`seq_vocab_size` 512 → 实际 55，可省约 5.8 万参数 | `args_parser.py:102` |
| **T10** | 🟢 低 | 清理 `models/model.py` 中被注释掉的旧实现（L239-316, L521-526），归档到 git 历史即可 | `models/model.py` |
| **T11** | 🟢 低 | 移除未使用的 `GCN` 类（`models/model.py:158-167`，基线遗留） | `models/model.py` |
| **T12** | 🟢 低 | 删除 `print(f"[DEBUG] fingerprint shape: ...")` | `dataset/dataset.py:244` |
| **T13** | 🟡 中 | **补齐融合权重实验**：跑满 1000 episodes × 3 数据集 × ≥3 seed，产出正式图；补 1-shot 版本。**当前状态**：1000-episode 单 seed 10-shot 三数据集已完成（12-15 23:30），1-shot 探针三数据集已完成（12-16 23:50，§6.15），三联图/统计表齐全；**剩余**：≥3 seed 训练（现有权重均只有 seed0，`run_seeds.sh` 已备好但未跑）、`per_view_summary.md` 合并 1-shot 行 | `experiments/fusion_analysis/` |
| **T15** | 🟡 中 | **MAML 内循环异常被掩盖**：`models/maml.py:189` 的 `except RuntimeError` 打印完 traceback 后**没有 re-raise**，导致真正的原因（如 CUDA OOM）被后续 `UnboundLocalError: local variable 'gradients' referenced before assignment`（`models/maml.py:196`）顶替，调试时极易误判。建议在 `except` 块末尾加一行 `raise`（一行改动，只影响诊断，不改行为）。**因"不动主模型代码"的约束，此处只记录不修改** | `models/maml.py:189-196` |
| **T16** | ✅ **已完成** | **门控饱和坍塌的修复方案**（§6.12 → §6.16）：温度 softmax + 熵正则 + 负载均衡 + 视图丢弃 + warmup（`gate_*` 参数，默认关闭）。200-ep 对照实验已完成：改进版对 sider（两 shot）与 10-shot muv/tox21 有效；1-shot tox21/muv 用 tuned 参数（warmup0.1/ent0.05/bal0.1）后逐分子熵 0→1.031/0.365，坍塌被修复。**剩余**：口径统一（10-shot 用原参数、1-shot 用 tuned，见 §6.16(d) 末注） | `models/model.py::TriViewFusion`、`meta_learner.py`、`args_parser.py`、`experiments/fusion_analysis/` |
| **T17** | 🔴 高 | **`fusion_layer` 随机重建修复**：把它从 `forward` 内部移到 `__init__` 注册为真正的子模块（上游 FGHS 同样有此缺陷，且导致 eval 不可复现）。**改动会改变基线数字**，必须作为独立消融 E6 单独报告 | `models/base_encoder.py:409` |
| **T18** | 🟡 中 | **补齐早期动态阶段的证据**：SIDER 在 ep200 就已坍塌，里程碑快照（粒度 200 ep）拍不到它"动态"的那一段。已备好 `experiments/fusion_analysis/run_early_dynamics.sh`（短跑 + 每 10 ep 存权重，约 30 min/数据集），**GPU 现已空闲可跑，尚未运行** | `experiments/fusion_analysis/` |
| **T19** | 🟡 中 | **修 `run_muv_after.sh` 的显存放行条件**：现在只看"瞬时空闲显存 ≥ 12 GB"，会在别的数据集**采集阶段**挤爆显存（实测已导致 SIDER 采集 OOM，见 §6.7）。应改为「没有其它采集进程在跑」**或**「空闲显存 ≥ 12 GB 且留出 ≥ 8 GB 给并发采集峰值」。本次 MUV 采集已完成（12-15 23:30），**脚本本身仍未修改**，后续多 seed 运行时仍需先修 | `experiments/fusion_analysis/run_muv_after.sh` |
| **T20** | ✅ **已完成** | **1-shot 融合权重探针（3 数据集 × 1000 ep × seed0）已完成**（`run_1shot_probe.sh`，12-16 23:32 采集完成、23:50 图/表与 per-view diag 完成）：三数据集均完全坍塌到元素视图（α=0/1/0，H=0），且门控"锁错视图"（元素视图并非最佳单视图）——**与 10-shot 结论相反，见 §6.15**。1-shot 多 seed 待补（归入 T13） | `experiments/fusion_analysis/` |
| **T21** | 🔴 高 | **修 MUV 的评测协议**：仓库默认 query 按原始比例抽 16 个，MUV 正样本率 0.2% ⇒ query 里几乎无正样本，`roc_auc_score` 直接报错。主实验需改用**类别平衡 query**（`eval_per_view.py` 里已有可用实现）或固定正样本比例采样 | `dataset/sampler.py`、`meta_learner.py` |
| **T22** | 🟡 中 | **元素视图官能团词表索引冲突**：`ELEMENT_KG["S"] = ["Thiol","Sulfonyl"]` 但两者都不在 `group2idx` 里，`group2idx.get(group, len(group2idx))` 让它们**都落到 index 7** ⇒ 巯基与砜基无法区分（含硫分子占比 MUV 45.8%）。修法：把 Thiol/Sulfonyl 补进 `group2idx` 并同步 `extra_x` 的特征维度 | `dataset/element_view_utils.py:10-32` |
| **T14** | 🟡 中 | **模型改名后同步**：若采纳 T1 的改名，需同步更新 `experiments/fusion_analysis/` 内的类名引用与图注 | `experiments/fusion_analysis/` |

### 风险与注意事项

1. **🔴 双重嵌入修复改变了模型基线（最高优先级，见 §3.5）**：原始 FGHS 公开代码中，原子类型与手性特征在进入 GNN 前已完全塌缩（实测：所有原子共用同一个常量向量）。本项目已修复。这意味着：
   - **E0 ≠ 论文的 FGHS 行**，E0 的数字很可能显著高于论文值；
   - 论文必须明确声明对比的是"论文报告值"还是"修复后的重跑值"，最好**两者都给**；
   - 建议把"修复前后对比"做成独立的一节，这是工作二一个有分量、且区别于三大创新点的额外贡献。

2. **🔴 命名冲突**：论文 Table 3/4 中的 `KRGTS` 是 FGHS 的消融基线，而本项目也叫 KRGTS。论文写作时极易被审稿人/读者误读，务必改名（T1）。

3. **⚠️ 二阶梯度兼容性是序列视图的隐性陷阱（已修复，见 §2.1(f)）**：`nn.MultiheadAttention` 在 CUDA 上默认走融合 SDPA 算子，其 backward **不支持 double-backward**，而 MAML 二阶元梯度必须要。这说明：
   - **任何新加入序列/Transformer 模块的改动，都必须在 `--second_order 1` 下验证**，只在一阶下测过是不够的；
   - 论文中若有消融涉及序列视图，**必须说明是在二阶设置下训练的**；
   - 建议在代码里保留 `need_weights=True` 的注释（已加），避免后人"优化"回 `False` 导致再次崩溃。

4. **⚠️ `README.md` 仍是 FGHS 原文**：目前描述的模型与实际代码不一致，论文配套仓库的可复现性受影响（T8）。

5. **⚠️ 序列视图可能带来增益归因困难**：动态融合的门控权重由 `z_cat` 决定，而 `z_cat` 包含 `z_seq`。若 `z_seq` 本身信息量不足，门控会学会把它的权重压到 0，模型退化为 FGHS —— **这不是 bug，但必须通过 `last_view_alpha` 的统计来证明序列视图确实被用上了**（见 T3）。

5b. **🔴 门控饱和坍塌（已实测，见 §6.12）**：1000-episode 训练后三视图门控坍塌成
   "只用元素视图"（$H(\bar\alpha)=0.010$、逐分子 std ~1e-6、99.3% 样本 one-hot）。
   - 这意味着**创新点 I3 在收敛点上失效**，主实验若只报终态数字会直接暴露这一点；
   - 但 ep200 时动态性是真实的（$H=1.074$、std 0.132），所以这是**可诊断、可修复**的问题；
   - 论文建议：**同时报告早期与终态** + 坍塌轨迹图 + 至少一个解法实验（E7 熵正则）。

5c. **🔴 上游 FGHS 的 `fusion_layer` 每次前向随机重建（见 §6.12(d)）**：
   `models/base_encoder.py:409` 在 `forward` 内新建 `nn.Linear`，既**不被优化器更新**
   又**每次前向重新随机化**。实测 eval 模式同一输入两次前向差异 **28%**，
   即模型输出**不可复现**，评测本身带额外方差。
   - 这是**上游就有的缺陷**，论文报告的 FGHS 数字同样带它；
   - 修它会改变基线数字，因此必须作为独立消融（E6）单独报告，不能顺手改掉；
   - 写作时若不声明，审稿人复现会遇到"同样的权重跑出不同结果"的问题。

6. **对齐损失与 MAML 二阶梯度的交互**：`--second_order 1` 意味着对齐损失也要计算二阶导。`view_align_w=0.01` 的默认值下，理论上梯度会被压制，但**需实测确认二阶导不会导致 NaN / 梯度爆炸**。

7. **对齐损失在 `use_seq_view=0` 时仍会计算结构↔元素对齐**（`models/model.py:435-439`），此时 `align_loss` 只有 `L_se` 一项且分母为 `w_e`（因 `w_s` 不在 `weight_terms` 中）。这是**有意设计**（E3 消融），但需在论文中说明。

8. **`use_element_view` 的退化行为**：若 `data.x_element` 不存在，`z_element = z_struct`（`models/model.py:376`），此时结构↔元素对齐项退化为"结构视图与自身的对齐"，恒为 0 附近的无意义项。当前流程中元素视图始终存在，但**若未来更换数据集需注意**。

9. **预训练权重兼容性**：`forward_embedded` 与原 `forward` 参数兼容，`pretrained/supervised_contextpred.pth` 应可正常加载，但**未实测**。

10. **MUV 数据量巨大**（93 127 分子），预处理耗时长（Tox21 7831 分子约需 5 分钟，其中 `Sample_Groups` 为每个分子重建 `FragmentCatalog`，是主要瓶颈），序列视图会让 `data.pt` 体积显著增大（每分子 128 个 int64 = 1 KB）。

11. **⚠️ MAML 内循环的异常会被掩盖（T15）**：`models/maml.py:189` 捕获 `RuntimeError` 后只 `traceback.print_exc()` 而不 re-raise，随后 `models/maml.py:196` 访问未赋值的 `gradients`，抛出 `UnboundLocalError`。
    实际发生的错误（实测：CUDA OOM）只出现在**打印出来的 traceback** 里，而异常本身报的是 `UnboundLocalError`。
    本项目的 MUV 重试逻辑因此改用 `grep -aqE "OutOfMemoryError|CUDA out of memory"` 判断日志
    （`experiments/fusion_analysis/run_muv_after.sh`），
    但**主模型代码本身未修改**（遵循"不动整体模型代码"的约束）—— 建议后续加一行 `raise`。

---

## 9. 附录

### 9.1 关键文件索引

| 文件 | 行数 | 在本项目中的角色 |
|---|---:|---|
| `run.py` | 124 | 训练入口（`Runner.run()` 循环 + 结果落盘到 `result/`） |
| `args_parser.py` | 140 | 全部超参（含 19 个新增） |
| `meta_learner.py` | 846 | 元学习主循环：`update_inner` / `train_step` / `test_step` / 任务与辅助任务采样 |
| `models/model.py` | 561 | **KRGTS 主模型**：三视图编码 + 动态融合 + 跨视图对齐 |
| `models/base_encoder.py` | 414 | GNN 编码器（含双重嵌入修复） |
| `models/relation.py` | 115 | 任务感知关系推理 `TaskRelationNet`（**未改动**） |
| `models/HGNN.py` | 173 | 多关系图神经网络 `HMRGNN`（**未改动**） |
| `models/selector.py` | 78 | 元任务采样器 + 辅助任务采样器（**未改动**） |
| `models/maml.py` | 234 | MAML 封装（learn2learn 移植） |
| `models/loss.py` | 22 | NT-Xent 对比损失（**未改动**） |
| `dataset/dataset.py` | 294 | 数据集 + SMILES 分词 + 元素视图 + 指纹提取 |
| `dataset/element_view_utils.py` | 89 | 元素-官能团层级图构造（**未改动**） |
| `dataset/sampler.py` | 38 | 少样本 support/query 采样（**未改动**） |
| `explight.py` | 171 | 日志 / dump 路径 / 模型描述（**未改动**） |
| `experiments/fusion_analysis/fusion_common.py` | — | 实验共用工具：构造超参 / 训练 / 采集 α / 落盘 |
| `experiments/fusion_analysis/collect_fusion_weights.py` | — | 融合权重采集主脚本 |
| `experiments/fusion_analysis/plot_fusion_weights.py` | — | 三联图 + CSV 表格视图绘制 |
| `experiments/fusion_analysis/plot_token_attention.py` | — | 序列视图 token 级注意力（等价注意力补丁） |
| `experiments/fusion_analysis/make_final_figure.py` | — | **参考图同款三联图**（A 雷达 / B token 注意力 / C 热力） |
| `experiments/fusion_analysis/summarize_results.py` | — | 由逐分子 α 现算动态性统计量，输出论文表格 |
| `experiments/fusion_analysis/{run_all,run_muv_after,finalize}.sh` | — | 一键跑 / MUV 显存队列 / 采集结束后自动出图出表 |
| `experiments/fusion_analysis/run_seeds.sh` | — | 多 seed 采集（≥3 seed，显存感知调度，结果自动合并；已备好未跑） |
| `experiments/fusion_analysis/run_1shot_probe.sh` | — | 1-shot 探针一键脚本（采集 + per-view diag + 1-shot 图/表，§6.15） |
| `experiments/fusion_analysis/eval_per_view.py` | — | 单视图 one-hot 消融（门控强制 one-hot 的 meta-test AUROC，类别平衡 query） |
| `experiments/fusion_analysis/run_early_dynamics.sh` | — | 早段动态采样（短跑 + 每 10 ep 存快照；尚未运行，T18） |
| `experiments/fusion_analysis/snapshot_ckpts.py` | — | 里程碑权重快照（每 200 ep） |
| `run_main_queue.sh` | — | 主实验（`run.py`）串行队列：3 数据集 × {1,10}-shot 依次执行（tmux 会话 `main`） |
| `experiments/fusion_analysis/test_resume.py` | — | 训练状态存取的单元测试（模型/优化器/采样器/RNG 全项校验） |
| `experiments/fusion_analysis/{tmux_run,tmux_status}.sh` | — | tmux 断网保护 / 进度查看 |
| `experiments/fusion_analysis/diagnose_gate.py` | — | **门控坍塌诊断**：三视图嵌入范数 / logits / softmax 饱和度 |
| `experiments/fusion_analysis/measure_alpha_trajectory.py` | — | **坍塌轨迹测量**：逐个里程碑 checkpoint 复测 α |
| `experiments/fusion_analysis/plot_alpha_trajectory.py` | — | 坍塌轨迹图（α 随 episode 变化 + 逐分子离散度塌缩） |
| `experiments/fusion_analysis/update_progress_dynamism.py` | — | 把采集结果现算成统计量并**自动回填** progress.md 的标记块（`finalize.sh` 调用） |
| `experiments/fusion_analysis/run_gated_fusion.sh` | — | 本次任务的基线采集：3 数据集 × {1,10}-shot / seed0 / 200 ep（§6.16） |
| `experiments/fusion_analysis/run_improved_chain.sh` | — | 串行实验链：等基线→补跑 10-shot→出基线图→跑改进 6 配置→出改进图与对比表（§6.16） |
| `experiments/fusion_analysis/compare_gate.py` | — | 汇总基线 vs 改进 vs tuned 的坍塌指标，输出 `gate_collapse_comparison.md`（§6.16） |
| `experiments/fusion_analysis/fix_sider_10shot.sh` | — | 用已存权重补采 sider 10-shot（降分子数避 OOM），重出 10-shot 两类图（§6.16） |
| `experiments/fusion_analysis/rerun_1shot_tuned.sh` | — | 1-shot tox21/muv 调参重跑（warmup0.1/ent0.05/bal0.1），验证 warmup 诊断（§6.16） |
| `experiments/fusion_analysis/rerun_1shot_final.sh` | — | 1-shot 三数据集统一参数重跑（tuned+alpha floor 0.1），最终版（§6.16） |

### 9.2 复现命令

```bash
# 激活环境
conda activate KRGTS

# 完整模型（默认：三视图 + 对齐 + 动态融合）
python run.py --dataset tox21 --n_support 10 --train_auxi_task_num 9 --test_auxi_task_num 9

# 1-shot
python run.py --dataset tox21 --n_support 1 --train_auxi_task_num 9 --test_auxi_task_num 9

# E0 基线（关闭序列视图与对齐 → 退化为「修复后的 FGHS」）
python run.py --dataset tox21 --n_support 10 --train_auxi_task_num 9 --test_auxi_task_num 9 \
    --use_seq_view 0 --use_view_align 0

# E1 仅序列视图（不开对齐）
python run.py --dataset tox21 --n_support 10 --train_auxi_task_num 9 --test_auxi_task_num 9 \
    --use_view_align 0

# 加载预训练编码器
python run.py --dataset tox21 --n_support 10 --mol_pretrain_load_path pretrained/supervised_contextpred.pth
```

结果写入 `result/{dataset}_{1|10}shot.txt`（`run.py:85-106`）。

### 9.3 与上游 FGHS 仓库的同步

```bash
git clone https://github.com/LeBron-spizike/FGHS.git /tmp/FGHS_orig
cd /tmp/FGHS_orig/FGHS
# 逐文件语义 diff（忽略空白）
for f in args_parser.py run.py meta_learner.py dataset/dataset.py \
         models/model.py models/base_encoder.py models/maml.py models/__init__.py; do
  diff -u -w -B "$f" "/home/hc/work/ysy/KRGTS-public/$f"
done
```

---

*文档结束。后续每次合入新特性或跑出实验结果，请同步更新 §5 验证状态与 §6 待办表。*
