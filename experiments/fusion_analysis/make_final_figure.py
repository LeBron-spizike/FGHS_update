#!/usr/bin/env python
"""参考图同款三联图：三视图动态融合权重的完整可视化。

对应参考图的 A / B / C 三个面板：

* **Panel A —— 逐任务视图偏好（雷达图）**
  每个数据集一张雷达图，轴为该数据集的 meta-test 任务，三条折线为
  结构 / 元素 / 序列三视图在每个任务上的平均融合权重 α。

* **Panel B —— 序列视图的 token 级注意力（模型"在看哪里"）**
  参考图的 Panel B 展示"模型把注意力放在哪里"。分子性质预测里的等价物是
  **序列视图在 SMILES 的哪些 token 上用力**。每个分子一行：
  左边是按注意力深浅着色的 SMILES token 色带，右边是该分子的三视图
  融合权重堆叠条（结构 / 元素 / 序列）。

* **Panel C —— 视图贡献热力图**
  行 = 三视图，列 = 全部 meta-test 任务（按数据集分组），单元格 = 平均 α。

Panel A / C 完全复用 ``plot_fusion_weights.py`` 的绘图函数；
Panel B 复用 ``plot_token_attention.py`` 的等价注意力补丁与采集函数。
**不修改项目主模型代码。**

用法
----
    python make_final_figure.py --ckpt outputs/weights/tox21_10shot_seed0.pkl
"""

import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                        # noqa: E402
import matplotlib.patheffects as pe                   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Rectangle               # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import (                            # noqa: E402
    DATASETS, DATASETS_CN, FIGURE_DIR, NUM_VIEWS, VIEW_NAMES, WEIGHT_DIR,
    build_model_args, load_model, PROJECT_DATA_ROOT,
)
from plot_fusion_weights import (                      # noqa: E402
    BASELINE, GRIDLINE, INK_PRIMARY, INK_SECONDARY, LABELS, SERIES_COLORS,
    SEQUENTIAL_BLUE, SURFACE, draw_heatmap, draw_radar, load_all, merge_group,
    select_groups, setup_fonts,
)
from plot_token_attention import (                    # noqa: E402
    collect_token_attention, patch_blocks_to_capture_attention,
)

FIG_LABELS = {
    'zh': {
        'panel_b': 'Panel B  ·  序列视图的 token 级注意力（模型"在看哪里"）',
        'panel_b_note': '左：SMILES token 色带，深浅 = 该 token 被接收到的注意力；'
                        '右：该分子的三视图融合权重 α（和为 1）',
        'mol_tag': '分子',
        'alpha_seq': 'α_seq',
        'tok_col': 'SMILES token 注意力',
        'alpha_col': '三视图融合权重',
        'fig_title': '三视图动态融合权重分布（{datasets}）',
        'fig_sub': 'KRGTS · 门控权重 $\\alpha$ 逐样本自适应；Panel A/C 为 meta-test '
                   '任务级统计，Panel B 为单分子视角',
    },
    'en': {
        'panel_b': 'Panel B  ·  Token-level attention of the sequence view (where the model looks)',
        'panel_b_note': 'Left: SMILES token strip, depth = attention received; '
                        'right: per-molecule tri-view fusion weights (sum to 1)',
        'mol_tag': 'Molecule',
        'alpha_seq': 'α_seq',
        'tok_col': 'SMILES token attention',
        'alpha_col': 'Tri-view fusion weight',
        'fig_title': 'Tri-view dynamic fusion weight distribution ({datasets})',
        'fig_sub': 'KRGTS · gate weights $\\alpha$ adapt per sample; Panels A/C are '
                   'task-level statistics, Panel B is per-molecule',
    },
}


# =====================================================================
# Panel B —— token 色带 + 融合权重堆叠条
# =====================================================================
def draw_token_strip(ax, rec):
    """画一条 SMILES token 色带，颜色深浅 = 该 token 被接收到的注意力。

    色带只占单元格中间一条带（ylim 上下留白），这样它与右栏的信息块
    在视觉上是齐平的，而不是被拉满整行。
    """
    tokens, attn = rec['tokens'], rec['attn']
    n = len(tokens)
    if n == 0:
        ax.axis('off')
        return
    cmap = LinearSegmentedColormap.from_list('seq_blue', SEQUENTIAL_BLUE)
    vmax = max(float(np.max(attn)), 1e-6)

    for j, tok in enumerate(tokens):
        w = float(attn[j]) / vmax
        ax.add_patch(Rectangle((j, 0), 1.0, 1.0, facecolor=cmap(w),
                               edgecolor=SURFACE, linewidth=1.2))
        ax.text(j + 0.5, 0.5, tok, ha='center', va='center', fontsize=6.2,
                color='#ffffff' if w > 0.55 else INK_PRIMARY)

    ax.set_xlim(0, n)
    ax.set_ylim(-0.95, 1.95)        # 上下留白 → 色带居中
    ax.axis('off')


def draw_info_cell(ax, rec, row_idx, FL):
    """右栏信息块：分子编号 + α_seq / SMILES / 三视图融合权重堆叠条 / 数值。"""
    a = rec.get('alpha')
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    tag = ''
    if a is not None:
        tag = '   %s = %.2f' % (FL['alpha_seq'], float(a[2]))
    ax.text(0.0, 0.94, '%s %d%s' % (FL['mol_tag'], row_idx + 1, tag),
            color=INK_PRIMARY, fontsize=8.6, ha='left', va='top',
            fontweight='semibold')

    smi = rec['smiles']
    if len(smi) > 46:
        smi = smi[:46] + '…'
    ax.text(0.0, 0.72, smi, color=INK_SECONDARY, fontsize=6.4,
            ha='left', va='top')

    if a is None:
        return
    # 堆叠条（用 axes 坐标画，高度固定）
    x = 0.0
    for v in range(NUM_VIEWS):
        w = float(a[v])
        if w <= 0:
            continue
        ax.add_patch(Rectangle((x, 0.30), w, 0.20, transform=ax.transAxes,
                               facecolor=SERIES_COLORS[v], edgecolor=SURFACE,
                               linewidth=1.2, clip_on=False))
        x += w
    # 段内数值 + 段下方的视图短名（身份不只靠颜色承载）
    x = 0.0
    for v in range(NUM_VIEWS):
        w = float(a[v])
        if w >= 0.13:
            ax.text(x + w / 2.0, 0.40, '%.2f' % w, transform=ax.transAxes,
                    fontsize=6.2, color='#ffffff', ha='center', va='center')
        ax.text(x, 0.20, '%s %.2f' % (LABEL_SHORT[FL['lang']][v], w),
                transform=ax.transAxes, fontsize=6.0, color=INK_SECONDARY,
                ha='left', va='center')
        x += w


LABEL_SHORT = {
    'zh': ['结构', '元素', '序列'],
    'en': ['Str', 'Ele', 'Seq'],
}


# =====================================================================
def gather_token_records(ckpt, dataset, task, n_show, n_support, n_query,
                         gpu, cuda, lang):
    """加载模型并采集 Panel B 需要的 token 注意力记录。"""
    from meta_learner import MetaLearner

    model_args = build_model_args({
        'dataset': dataset, 'data_root': PROJECT_DATA_ROOT,
        'n_support': n_support, 'n_query': n_query,
        'cuda': cuda, 'gpu': gpu,
    })
    device = torch.device('cuda:{}'.format(gpu)
                          if (torch.cuda.is_available() and cuda) else 'cpu')
    print('Panel B 设备：%s' % device)

    patch_blocks_to_capture_attention()
    meta_learner = MetaLearner(model_args, device)
    model = meta_learner.maml.module
    model.load_state_dict(load_model(ckpt, map_location=device), strict=True)

    test_range = meta_learner.test_task_range
    task_id = task if task is not None else int(test_range[0])
    # 先多采一些分子，再按 α_seq 从大到小挑 —— 否则只会拿到 query 集里
    # 最靠前的 n_show 个，"挑序列视图真正用上了的分子"就落空了。
    n_collect = max(n_show * 8, 32)
    recs = collect_token_attention(meta_learner, task_id, n_show=n_collect,
                                    n_support=n_support, n_query=n_query)
    with_alpha = [r for r in recs if r.get('alpha') is not None]
    if with_alpha:
        # 优先展示"序列视图真的被用上了"的分子（α_seq 最大），最能说明问题
        with_alpha.sort(key=lambda r: -float(r['alpha'][2]))
        recs = with_alpha[:n_show]
    else:
        recs = recs[:n_show]
    del meta_learner
    torch.cuda.empty_cache()
    return recs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weight_dir', default=WEIGHT_DIR)
    parser.add_argument('--ckpt', default=None, type=str,
                        help='Panel B 用的模型权重（默认取 weight_dir 下第一个 .pkl）')
    parser.add_argument('--dataset', default='tox21', choices=list(DATASETS),
                        help='Panel B 所属数据集')
    parser.add_argument('--task', default=None, type=int, help='Panel B 的 meta-test 任务 id')
    parser.add_argument('--n_show', default=4, type=int, help='Panel B 展示几个分子')
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--n_query', default=64, type=int)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    parser.add_argument('--lang', default='zh', choices=['zh', 'en'])
    parser.add_argument('--dpi', default=300, type=int)
    parser.add_argument('--out', default=os.path.join(FIGURE_DIR, 'fusion_final.png'))
    args = parser.parse_args()

    resolved = setup_fonts(args.lang)
    L = LABELS[resolved]
    FL = FIG_LABELS[resolved]
    FL['lang'] = resolved
    print('语言：%s' % resolved)

    groups = load_all(args.weight_dir, None)
    keys = select_groups(groups, None)
    print('数据集：%s' % ', '.join('%s(%d-shot)' % (k[0], k[1]) for k in keys))

    # ---------- Panel B 的数据 ----------
    ckpt = args.ckpt
    if ckpt is None:
        cands = [f for f in sorted(os.listdir(args.weight_dir)) if f.endswith('.pkl')]
        if not cands:
            raise SystemExit('找不到 .pkl 模型权重（--ckpt 可手动指定）')
        ckpt = os.path.join(args.weight_dir, cands[0])
    print('Panel B 权重：%s' % ckpt)
    recs = gather_token_records(ckpt, args.dataset, args.task, args.n_show,
                                args.n_support, args.n_query, args.gpu,
                                args.cuda, resolved)
    n_mol = max(len(recs), 1)

    # ---------- 画布 ----------
    # 画布高度随 Panel B 的分子数自适应，避免分子少时下半区留大片空白
    fig_h = 10.2 + n_mol * 0.75
    fig = plt.figure(figsize=(15.5, fig_h), facecolor=SURFACE)
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.05, 1.42, 1.00],
        hspace=0.34,
        left=0.055, right=0.965, top=0.900, bottom=0.050,
    )

    def panel_label(row, text, dy):
        y = gs[row, 0].get_position(fig).y1 + dy
        fig.text(0.055, y, text, color=INK_PRIMARY, fontsize=11,
                 ha='left', va='bottom', fontweight='semibold')

    # ---------- Panel A：雷达图 ----------
    subA = gs[0, :].subgridspec(1, len(keys), wspace=0.34 if len(keys) >= 3 else 0.16)
    for c, key in enumerate(keys):
        ds, n_shot = key
        task_ids, alphas = merge_group(groups[key])
        ax = fig.add_subplot(subA[0, c], projection='polar')
        draw_radar(ax, task_ids, alphas, L, DATASETS_CN.get(ds, ds), n_shot)
    panel_label(0, L['panel_a'], 0.018)

    # ---------- Panel B：token 注意力 + 融合权重条 ----------
    subB = gs[1, :].subgridspec(n_mol, 2, width_ratios=[3.55, 1.30],
                                 wspace=0.03, hspace=0.16)
    for i in range(n_mol):
        ax_tok = fig.add_subplot(subB[i, 0])
        ax_info = fig.add_subplot(subB[i, 1])
        if i < len(recs):
            draw_token_strip(ax_tok, recs[i])
            draw_info_cell(ax_info, recs[i], i, FL)
        else:
            ax_tok.axis('off')
            ax_info.axis('off')
    # Panel B 的标题与说明
    y_b = gs[1, 0].get_position(fig).y1
    fig.text(0.055, y_b + 0.055, FL['panel_b'], color=INK_PRIMARY, fontsize=11,
             ha='left', va='bottom', fontweight='semibold')
    fig.text(0.055, y_b + 0.030, FL['panel_b_note'], color=INK_SECONDARY,
             fontsize=8, ha='left', va='bottom')
    # 两个小列标题画在网格上方
    p0 = subB[0, 0].get_position(fig)
    p1 = subB[0, 1].get_position(fig)
    fig.text(p0.x0, p0.y1 + 0.012, FL['tok_col'], color=INK_SECONDARY,
             fontsize=7.5, ha='left', va='bottom')
    fig.text(p1.x0, p1.y1 + 0.012, FL['alpha_col'], color=INK_SECONDARY,
             fontsize=7.5, ha='left', va='bottom')

    # ---------- Panel C：热力图 ----------
    order = []
    for key in keys:
        ds, n_shot = key
        task_ids, alphas = merge_group(groups[key])
        order.append((ds, task_ids, alphas.mean(axis=1)))
    axC = fig.add_subplot(gs[2, :])
    draw_heatmap(axC, order, L)
    panel_label(2, L['panel_c'], 0.022)

    # ---------- 图例 ----------
    handles = [Line2D([0], [0], color=SERIES_COLORS[v], linewidth=2,
                      marker='o', markersize=5, markeredgecolor=SURFACE,
                      markeredgewidth=1.0, label=L['views'][v])
               for v in range(NUM_VIEWS)]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.965, 0.968),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
               handlelength=1.6, columnspacing=1.6)

    ds_names = ' / '.join(DATASETS_CN.get(k[0], k[0]) for k in keys)
    fig.suptitle(FL['fig_title'].format(datasets=ds_names), color=INK_PRIMARY,
                 fontsize=13.5, fontweight='semibold', x=0.055, ha='left', y=0.985)
    fig.text(0.055, 0.962, FL['fig_sub'], color=INK_SECONDARY, fontsize=8.5,
             ha='left', va='top')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE, bbox_inches='tight')
    fig.savefig(os.path.splitext(args.out)[0] + '.pdf', facecolor=SURFACE,
                bbox_inches='tight')
    print('图片已保存：%s (+ .pdf)' % args.out)


if __name__ == '__main__':
    main()
