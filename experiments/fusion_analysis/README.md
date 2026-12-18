# 三视图动态融合权重分布实验

对 **KRGTS**（本项目，毕业论文第二个工作）的 **三视图动态融合（Tri-View Dynamic Fusion）**
机制做可视化分析：在 meta-test 任务上逐分子记录 `TriViewFusion` 门控输出的权重
$\alpha \in \mathbb{R}^3$，观察三个视图（结构 / 元素 / 序列）在不同任务、不同分子上
被赋予了多少权重。

> **本目录不修改项目主模型代码。**
> 所有被复用的类（`KRGTS`、`MAML`、`MetaLearner`、`FewshotMolDataset`、
> `dataset_sampler`、`args_parser`、`explight`）都以 `import` 方式直接调用，
> 融合权重 $\alpha$ 只是**读取** `KRGTS.encode_mol` 写入的 `self.last_view_alpha`。

---

## 1. 三个视图

| 索引 | 视图 | 编码器 | 输出维度 |
|---:|---|---|---|
| 0 | 结构视图 structure | GIN（细粒度原子-键图） | 300 |
| 1 | 元素视图 element | GIN（原子-元素-官能团层级图） | 300 |
| 2 | 序列视图 sequence | SMILES Transformer | 300 |

融合方式（`models/model.py::TriViewFusion.forward`）：

$$
\alpha = \mathrm{softmax}\big(\mathrm{gate}([\,z_{str} \,\|\, z_{ele} \,\|\, z_{seq}\,])\big),
\qquad
z = \alpha_1 z_{str} + \alpha_2 z_{ele} + \alpha_3 z_{seq}
$$

$\alpha$ 的形状是 `[B, 3]` —— **每个分子一组权重**（逐样本自适应），三者和为 1。

---

## 2. 目录结构

```
experiments/fusion_analysis/
├── fusion_common.py             # 共用工具：构造超参 / 训练 / 采集 α / 落盘 / 训练状态存取
├── collect_fusion_weights.py    # 主脚本：训练 → 采集 α → 存 .npz
├── plot_fusion_weights.py       # 绘图：产出三联图 + CSV 表格视图
├── make_final_figure.py         # 参考图同款三联图（A 雷达 / B token 注意力 / C 热力图）
├── eval_per_view.py             # 单视图消融：门控强制 one-hot 的 meta-test AUROC
├── run_1shot_probe.sh           # 1-shot 探针（验证坍塌是否依赖 shot 数）
├── plot_token_attention.py      # 附加：序列视图的 token 级注意力可视化
├── summarize_results.py         # 把采集数据汇总成论文可直接用的表格
├── test_resume.py               # 训练状态存取的单元测试（不占 GPU）
├── diagnose_gate.py             # 门控坍塌诊断（嵌入范数 / logits / softmax 饱和度）
├── measure_alpha_trajectory.py  # 坍塌轨迹测量（逐个里程碑 checkpoint 复测 α）
├── plot_alpha_trajectory.py     # 坍塌轨迹图
├── update_progress_dynamism.py  # 把统计量自动回填进 progress.md
├── run_early_dynamics.sh        # 抓早期动态阶段（短跑 + 高频存权重）
├── run_all.sh                   # 三个数据集一键跑
├── run_seeds.sh                 # 多 seed 采集（≥3 seed，结果自动合并）
├── run_muv_after.sh             # MUV 显存队列（等 tox21/sider 跑完再独占显存）
├── finalize.sh                  # 采集结束后自动出图 + 出表
├── snapshot_ckpts.py            # 里程碑权重快照（防中断）
├── tmux_run.sh                  # 在 tmux 会话里跑（断网不中断）
├── tmux_status.sh               # 查看 tmux 会话 / 训练进度
├── README.md                    # 详细用法
├── logs/                        # 各数据集的训练日志
└── outputs/
    ├── weights/                 # *.npz（融合权重）+ *.pkl（模型权重）+ *.state.pkl（训练状态）
    ├── weights_ep200/           # ep200 快照的 *.npz（动态融合真正生效的那一版）
    └── figures/                 # fusion_weights.png / fusion_final.png / fusion_final_ep200.png / .pdf
```

---

## 3. 使用方法

### 3.1 一键跑三个数据集

```bash
cd experiments/fusion_analysis
bash run_all.sh                      # 默认 1000 episodes、10-shot、seed 0
bash run_all.sh 1000 10              # 指定 episodes 与 n_support
bash run_all.sh 1000 10 0            # 再指定 seed
```

> 首次运行会自动触发数据集预处理（`data/<dataset>/processed/`）。
> **MUV 有 93 127 个分子，预处理约需 45 分钟**；Tox21 约 5 分钟，SIDER 约 3 分钟。

**⚠️ GPU 显存**：MUV 的指纹（93 127 × 2214）与 SMILES 序列特征常驻显存（数 GB），
三个数据集同时跑会 `CUDA Out of Memory`。因此 `run_all.sh` 的调度是：
**tox21 / sider 并行 → MUV 独占显存**。
若显存更紧张，把三个数据集串行跑即可（`collect` 逐个调用）。

**⚠️ CPU 核数（本机只有 4 核）**：元学习流程里 CPU 侧并不轻 ——
`compute_similarity_chunk` 要对 2214 维指纹做大矩阵乘法，`dataset_sampler` 也要占 CPU。
实测两个采集进程各吃满 1 核，此时**再开第三个进程（哪怕是 CPU 版）会把训练拖慢到一半以下**。
跑实验时不要再并行开别的重活。

### 3.1b 多 seed 采集（≥3 seed 汇总）

论文里融合权重的统计量要报"均值±标准差"，需要多个 seed。
同一 `(数据集, shot)` 的多个 seed 会落成 `{dataset}_{n}shot_seed{seed}.npz`，
绘图与 `summarize_results.py` 会自动按 `(dataset, shot)` 合并（沿分子维拼接）。

```bash
bash run_seeds.sh                 # 默认 seed 0 1 2，三个数据集
bash run_seeds.sh 1 2             # 只跑 seed 1 / 2
DATASETS="tox21 sider" bash run_seeds.sh     # 只跑小数据集（省时间）
EPISODES=500 N_SUPPORT=1 bash run_seeds.sh   # 1-shot
FORCE=1 bash run_seeds.sh         # 强制重跑（默认跳过已存在的 npz）
```

显存策略与 `run_all.sh` 相同：tox21 / sider 并行，MUV 独占显存。
单轮三个数据集 ≈ 5 h，所以 3 个 seed 约 15 h，建议分批跑。

### 3.2 单独采集

```bash
python collect_fusion_weights.py --dataset tox21 --episodes 1000 --n_support 10 --seed 0
```

| 参数 | 默认 | 说明 |
|---|---:|---|
| `--dataset` | `tox21` | `tox21` / `sider` / `muv` |
| `--episodes` | 1000 | 元训练 episode 数；`0` 表示只采集不训练 |
| `--n_support` | 10 | support 集大小（1-shot 实验改成 1） |
| `--n_query` | 16 | query 集大小 |
| `--seed` | 0 | 随机种子 |
| `--log_every` | 100 | 训练日志间隔 |
| `--eval_every` | 0 | 训练中的 ROC-AUC 评测间隔（0 = 不评测） |
| `--save_every` | 200 | 中间权重保存间隔，便于提前中断 |
| `--max_molecules_per_task` | 256 | 每个测试任务最多采集多少个 query 分子的 α |
| `--ckpt` | 无 | 指定已有模型权重（则跳过训练） |
| `--force_train` | 0 | 即使已有同名权重也强制重训 |
| `--out_dir` | `outputs/weights` | 采集数据 `.npz` 与模型权重 `.pkl` 的输出目录（同一个） |

同 `(dataset, n_support)` 的多个 seed 会存成多个 `.npz`；
绘图时自动按任务维合并。

### 3.3 附加：token 级注意力可视化

参考图里的 Panel B 展示的是"模型在看哪里"。在分子性质预测里，最接近的可视化是
**序列视图到底在 SMILES 的哪些 token 上用力**。

```bash
python plot_token_attention.py \
    --ckpt outputs/weights/tox21_10shot_seed0.pkl \
    --dataset tox21 --n_show 6 \
    --out outputs/figures/token_attention.png
```

实现要点：

* 运行时给 `models.model.StableTransformerBlock.forward` 打**等价补丁**，
  把 `nn.MultiheadAttention` 的注意力矩阵留下来（原实现丢弃了它）。
  补丁与原实现的数学逐行一致 —— **实测输出最大绝对差 = 0.000e+00**，
  所以打补丁不会改变模型数值，只多留一个变量。
* 前向走 `MetaLearner` 的**真实推理路径**（同样的相似度矩阵、同样的任务节点）。
* 每个 token 的权重 = 有效 query 位置上"被接收到的注意力"的均值。

### 3.4 统计汇总（论文表格）

```bash
python summarize_results.py --out outputs/figures/fusion_summary.md
```

直接读 `outputs/weights/*.npz` 里的**逐分子 α** 现算所有统计量（不依赖
summary json 的字段版本），输出 markdown 表：

| 列 | 含义 |
|---|---|
| α_结构 / α_元素 / α_序列 | 三视图的平均融合权重 |
| H(ᾱ) | 平均权重分布的熵，上限 ln3 = 1.099；越大 = 整体偏好越集中 |
| 逐分子熵 均±std | 单分子权重分布的熵；**std 越大 = 融合越随样本变化** |
| 主导视图占比 | 每个视图作为 argmax 的分子比例 |

同 `(dataset, shot)` 的多个 seed 会自动合并（沿分子维拼接）。

### 3.5 绘图

```bash
python plot_fusion_weights.py                              # 默认读 outputs/weights/
python plot_fusion_weights.py --lang en                    # 英文标签
python plot_fusion_weights.py --csv outputs/figures/fusion_weights.csv
```

输出：

* `outputs/figures/fusion_weights.png`（300 dpi）+ `.pdf`（矢量，投稿用）
* `outputs/figures/fusion_weights.csv`（表格视图）

> `finalize.sh` 还会额外产出 **ep200 版**（`fusion_weights_ep200.png`）——
> 那是**动态融合真正生效**的那一版；终态（1000 ep）反而是坍塌的（见 §3.9）。

### 3.6 参考图同款三联图（推荐投稿版）

`make_final_figure.py` 把 A（雷达）/ B（token 注意力）/ C（热力图）合成**一张**图，
版式与参考图一致：

```bash
python make_final_figure.py \
    --ckpt outputs/weights/tox21_10shot_seed0.pkl \
    --dataset tox21 --n_show 4 \
    --out outputs/figures/fusion_final.png
```

| 参数 | 默认 | 说明 |
|---|---:|---|
| `--ckpt` | 自动找 `weight_dir` 下第一个 `.pkl` | Panel B 用的模型权重 |
| `--dataset` | `tox21` | Panel B 所属数据集 |
| `--task` | 第一个 meta-test 任务 | Panel B 的任务 id |
| `--n_show` | 4 | Panel B 展示几个分子 |
| `--weight_dir` | `outputs/weights` | Panel A / C 的 α 数据来源 |

Panel B 的分子按 `α_seq` 从大到小挑 —— 展示"序列视图真的被用上了"的分子，
最能说明"动态融合"不是摆设。`finalize.sh` 会在采集结束后自动调用本脚本。

**必须同时产出「终态」和「ep200」两版三联图**：

| 图 | 命令关键参数 | Panel B 状态 |
|---|---|---|
| `fusion_final.png` | `--ckpt outputs/weights/tox21_10shot_seed0.pkl`（1000 ep） | ❌ 序列视图已被关掉（α_seq≈1e-6），色带是**死视图** |
| `fusion_final_ep200.png` | `--weight_dir outputs/weights_ep200 --ckpt outputs/ckpt_snapshots/tox21_10shot_ep200.pkl` | ✅ α_seq≈0.19~0.50，序列视图参与融合 |

```bash
python make_final_figure.py \
    --weight_dir outputs/weights_ep200 \
    --ckpt outputs/ckpt_snapshots/tox21_10shot_ep200.pkl \
    --dataset tox21 --n_support 10 --n_show 4 \
    --out outputs/figures/fusion_final_ep200.png
```

论文/汇报**主图用 ep200 版**，终态版作为「训练到底会怎样」的对照 —— 两图并排
就是「动态融合 → 门控坍塌」的直接证据。

### 3.6b 单视图消融：门控到底选对了没有？

把门控**强制**成 one-hot（α = e_结构 / e_元素 / e_序列），再跑完整的 meta-test 评测，
看"坍塌赢家视图"是不是真的最有信息量：

```bash
python eval_per_view.py --ckpt outputs/weights/sider_10shot_seed0.pkl \
    --dataset sider --n_support 10 --n_query 64 \
    --out outputs/diag/sider_final_perview.json
```

四个模式（native / struct / element / seq）**共用同一组随机种子**（任务采样、
support/query 采样、dropout 都一样），所以是**配对比较**，差异只来自"用了哪个视图"。

> ⚠️ **协议偏离**：仓库默认 query 按原始比例抽 16 个。MUV 正样本率 0.2%，
> 16 个 query 里几乎必然没有正样本 ⇒ `roc_auc_score` 直接报错。
> 因此本脚本默认改用**类别平衡 query**（正负各抽固定数量，正样本数取全数据集最小可用量
> 以保证各任务 query 等长）。绝对数值不可与仓库默认协议对比，**相对差异有效**。

结果见 `outputs/diag/per_view_summary.md` 与 progress.md §6.13。

### 3.7 断点续跑（中断后从上次 episode 接着跑）

训练每 `--save_every` 个 episode 会写两份文件到 `outputs/weights/`：

| 文件 | 内容 | 用途 |
|---|---|---|
| `{ds}_{n}shot_seed{k}.pkl` | 仅模型权重 | 采集 / 画图 / 做 token 注意力 |
| `{ds}_{n}shot_seed{k}.state.pkl` | **完整训练状态** | `--resume` 续跑 |

**为什么只存模型权重不够**：元训练里除了模型本身，还有
meta 优化器（AdamW）、任务选择器与辅助任务选择器的**策略梯度优化器**、
以及 `MovingAVG` 的计数 —— 缺任何一个，"续跑"都会退化成"重新训练"。
`.state.pkl` 把这些**连同随机数状态**（python / numpy / torch）一起存下来，
因此续跑后的 episode 序列、任务采样、辅助任务采样都与"不中断地跑完"完全一致。

用法：

```bash
# 中断后直接重跑同一条命令即可（--resume 1 时会自动找 .state.pkl）
python collect_fusion_weights.py --dataset tox21 --episodes 1000 --n_support 10 --resume 1

# 或者显式指定状态文件所在目录
python collect_fusion_weights.py --dataset tox21 --episodes 1000 --out_dir outputs/weights --resume 1
```

`run_all.sh` / `run_seeds.sh` / `run_muv_after.sh` **默认已带 `--resume 1`**，
所以断网、SSH 掉线、机器重启之后，原样再执行一遍就会接着跑完。

日志里会明确写出来：

```
从训练状态续跑：已完成 400 / 1000 个 episode，接着跑到 1000
```

存盘用 `os.replace` 原子替换，训练中途被杀不会留下半个损坏的文件。
若找不到状态文件，会打印 `找不到训练状态文件 ...，改为从头训练` 并从头开始。

**超参一致性保护**：`.state.pkl` 里还存了当时的全部超参。续跑时若发现与当前
超参不一致（例如换了 `view_align_w`、`n_support`、`second_order`），会**直接报错**，
而不是把两套不同配置的训练混进同一个模型：

```
训练状态 .../tox21_10shot_seed0.state.pkl 的超参与当前不一致，不能续跑：
  view_align_w: 存档=0.01 当前=0.5
（确实要换配置重训，请加 --force_train 1 或删掉该 .state.pkl）
```

`command`（整条命令行）、`exp_id`、`exp_name` 这三个**非语义**字段不参与比对 ——
续跑时命令行本来就必然不同。

**单元测试**（不占 GPU，可随时跑）：

```bash
python test_resume.py
```

会校验：模型权重 / meta 优化器状态（`exp_avg`、`exp_avg_sq`、`step`）/
两个采样器权重 / `MovingAVG` / **随机数状态** 全部无损往返，
其中随机数一条是逐位比对（`expected == actual`）；另外还会验证
"只有命令行不同 → 允许续跑" 与 "实质超参不同 → 拒绝续跑" 两条保护。

### 3.8 用 tmux 跑，断网也不中断

SSH 断线会杀掉前台进程。用 tmux 把实验放进独立会话里就没事了：

```bash
# 在 tmux 会话 "fusion" 里跑（默认命令：run_all.sh）
bash tmux_run.sh

# 跑任意命令
bash tmux_run.sh "bash run_seeds.sh 1 2"
SESSION=exp2 bash tmux_run.sh "bash run_all.sh 500 10 1"
ATTACH=0 bash tmux_run.sh "..."          # 只启动，不进入（脚本里跑）
```

进去以后：

| 操作 | 按键 | 效果 |
|---|---|---|
| 脱离会话（**不停止任务**） | `Ctrl-b` 然后 `d` | 任务继续跑 |
| 重新进入 | `tmux attach -t fusion` | 回到现场 |
| 列出所有会话 | `tmux ls` | |
| 彻底结束会话 | `tmux kill-session -t fusion` | 任务被杀 |

不进去也能看进度：

```bash
bash tmux_status.sh
```

会打印 tmux 会话、采集进程、各数据集当前 episode / loss、里程碑快照、
可续跑的状态文件、已产出的图、以及显存占用。

> **注意**：正在执行的 bash 脚本**不要原地修改** ——
> bash 会记住自己读到文件里的字节偏移，改文件后它可能从错乱的位置继续执行。
> 改完正在跑的脚本，要先把进程停掉再重新启动。

### 3.9 门控坍塌诊断（本实验的关键发现）

Tox21 跑满 1000 episode 后，融合权重**完全坍塌**到元素视图：

```
结构视图: 7.197e-06      元素视图: 0.999991      序列视图: 1.345e-06
```

逐分子标准差 ~1e-6 ⇒ 门控输出几乎是**常数**。用里程碑 checkpoint 复测可以还原整个过程：

| checkpoint | α_结构 | α_元素 | α_序列 | 逐分子 std | $H(\bar\alpha)$ |
|---|---:|---:|---:|---|---:|
| ep200 | 0.203 | 0.424 | 0.373 | 5.0e-2 / 9.6e-2 / **1.4e-1** | **1.055** |
| ep400 | 0.292 | 0.526 | 0.182 | 2.6e-2 / 1.0e-1 / 8.0e-2 | 1.007 |
| ep600 | 0.040 | 0.927 | 0.032 | 1.1e-1 / 2.0e-1 / 8.7e-2 | 0.310 |
| ep800 | 0.006 | 0.989 | 0.005 | 2.7e-2 / 5.5e-2 / 2.9e-2 | 0.068 |
| ep1000 | 0.000 | 1.000 | 0.000 | 7.5e-7 / 1.1e-6 / 3.2e-7 | 0.000 |

**ep200 时动态融合是真实的**（三视图都在用、逐分子 std 0.14），
**长训练下则坍塌成常数**。机制是 softmax 饱和（99.3% 的样本 `max(α)=1.0`）
→ 未选中的视图梯度锁死 → 不可逆的 winner-take-all。

```bash
# 复测轨迹（逐个 checkpoint 重新做一次真实推理）
python measure_alpha_trajectory.py --dataset tox21 --cuda 0 \
    --json_out outputs/trajectory/tox21_traj.json

# 画轨迹图（多个数据集放同一张图：2 行 × N 列）
python plot_alpha_trajectory.py --json outputs/trajectory/tox21_traj.json
python plot_alpha_trajectory.py --json outputs/trajectory/*_traj.json

# 单个 checkpoint 的详细诊断（嵌入范数 / logits / 饱和度）
python diagnose_gate.py --ckpt outputs/weights/tox21_10shot_seed0.pkl --dataset tox21
```

**抓早期动态阶段**：里程碑快照的粒度是 200 episode，而 SIDER 在 ep200 就已经塌了 ——
早期那段"动态"的过程没被拍下来。`run_early_dynamics.sh` 用**短跑 + 高频存权重**
把早期轨迹的采样密度提上来：

```bash
bash run_early_dynamics.sh                    # 三个数据集各跑 100 ep，每 10 ep 存一次
EPISODES=200 bash run_early_dynamics.sh       # 跑长一点
DATASETS="sider muv" bash run_early_dynamics.sh
```

产出 `outputs/early_dyn_snapshots/`（每个里程碑一份权重）与
`outputs/early_dyn_alphas/{ds}_ep{N}/`（对应的逐分子 α），
可直接喂给 `measure_alpha_trajectory.py --snap_dir`。

---

## 4. 产出图的结构

有**两套**产出图，Panel A / C 完全一致，只是 Panel B 不同：

| 面板 | `plot_fusion_weights.py` | `make_final_figure.py`（参考图同款） |
|---|---|---|
| **Panel A** | 雷达图（每数据集一张，轴 = meta-test 任务） | 同左 |
| **Panel B** | 小提琴图（每数据集一张，3 个视图）—— 逐分子 α 的分布 | **token 级注意力**：SMILES token 色带 + 该分子的三视图融合权重条 |
| **Panel C** | 热力图（行 = 视图，列 = 全部任务，按数据集分组） | 同左 |

各面板回答的问题：

| 面板 | 形式 | 回答的问题 |
|---|---|---|
| **Panel A** | 雷达图（每数据集一张，轴 = meta-test 任务） | **逐任务**：哪个视图在哪个任务上被偏好？ |
| **Panel B** | 见上表 | **逐分子**：融合是"动态"的还是接近固定权重？模型在看 SMILES 的哪些 token？ |
| **Panel C** | 热力图（行 = 视图，列 = 全部任务，按数据集分组） | **汇总**：各视图的平均贡献占比 |

> **两版都要出**：终态版 `fusion_final.png` 的 Panel B 因序列视图被关掉而无信息量，
> 真正可用的主图是 ep200 版 `fusion_final_ep200.png`（生成命令见 §3.6）。

配色与规范：
* 三视图用分类色槽 1/2/3（蓝 `#257de0` / 橙 `#f47230` / 青 `#00b894`），
  已通过 `validate_palette.js` 的 all-pairs 校验
  （最差 CVD ΔE 12.6、正常视觉 ΔE 23.0，均达标）；
* 热力图用**单色相顺序色阶**（蓝，浅→深），因为 $\alpha$ 是量级而非极性；
* 图例 + 顶点直接标注同时存在，identity 不靠颜色单独承载；
* 虚线只用于参考线（"均匀分配 1/3"），网格线一律实线细线。

---

## 5. 输出数据格式

`outputs/weights/{dataset}_{n}shot_seed{seed}.npz`
（同目录下的 `{...}.pkl` 是对应的模型权重，用于断点续跑）：

| 键 | 形状 | 含义 |
|---|---|---|
| `dataset` | str | 数据集名 |
| `n_support` | int | shot 设置 |
| `seed` | int | 随机种子 |
| `episodes` | int | 训练 episode 数 |
| `task_ids` | `[n_task]` | meta-test 任务 id |
| `alphas` | `[n_task, n_mol, 3]` | **逐分子**融合权重，三列 = 结构/元素/序列 |

同时会写一份 `{...}_summary.json`，含全局均值/标准差、逐任务均值，以及
**量化"动态性"的统计量**：

| 字段 | 含义 |
|---|---|
| `dynamism.entropy_of_mean_alpha` | $H(\bar\alpha)$：平均权重分布的熵。越大 = 整体上某视图越占优（偏好强）；理论上限 $\ln 3 = 1.0986$ |
| `dynamism.per_molecule_entropy_mean` | 逐分子熵的均值。越小 = 单个分子上的权重越"硬"（集中在某一个视图） |
| `dynamism.per_molecule_entropy_std` | 逐分子熵的标准差。**这个量越大，说明融合越随样本变化** |
| `dynamism.dominant_view_ratio` | 每个视图作为 argmax 的分子占比 |

> 这几个量正是回答审稿人"你的动态融合到底有多动态"的直接证据：
> `entropy_of_mean_alpha` 大 = 任务级偏好明确；
> `per_molecule_entropy_std` 大 = 样本级自适应明显。
> 两者的组合能把「按任务静态切换」与「按样本动态自适应」区分开。

---

## 6. 采集流程说明

`collect_fusion_weights()` 完整复刻 `MetaLearner.test_step` 的流程，区别只在最后一步：

1. 采样 support / query（`dataset_sampler`，`inductive=True`）；
2. 用训练好的 task embedding 采样辅助任务（`sample_auxiliary`）；
3. MAML 内循环在 support 上适配（`model.adapt`），损失含分类损失 + 对齐损失；
4. 在 query 上前向，**读取** `model.last_view_alpha` 收集 α。

因此采集到的 α 与模型真实推理时的融合行为一致。
