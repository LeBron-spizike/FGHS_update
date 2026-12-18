#!/usr/bin/env python
"""门控坍塌轨迹图：把 ``measure_alpha_trajectory.py`` 的测量结果画成论文图。

回答的问题是：**"动态融合"在训练过程中到底发生了什么？**

布局：2 行 × N 列（N = 数据集个数）

* **上排 —— 平均融合权重 α 随训练 episode 的变化**（三条线 = 三视图）
  可以看到门控如何从"三视图都用"逐渐漂移到"只用元素视图"。
* **下排 —— 逐分子权重标准差随训练的变化**
  这是"动态性"的直接度量：标准差大 = 权重随分子变化（真正的逐样本自适应）；
  标准差趋近 0 = 门控输出退化成**常数**（one-hot），此时模型已经不再动态。

用法
----
    # 先测量（耗时，需要加载模型）
    python measure_alpha_trajectory.py --dataset tox21 --cuda 0 \
        --json_out outputs/trajectory/tox21_traj.json
    # 再绘图（秒级）
    python plot_alpha_trajectory.py --json outputs/trajectory/tox21_traj.json
    # 多数据集（每个数据集一个 JSON）
    python plot_alpha_trajectory.py --json outputs/trajectory/*_traj.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                        # noqa: E402
import matplotlib.patheffects as pe                   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import FIGURE_DIR                  # noqa: E402

SERIES_COLORS = ['#257de0', '#f47230', '#00b894']
INK_PRIMARY = '#191919'
INK_SECONDARY = '#666666'
GRIDLINE = '#e7e7e7'
BASELINE = '#c2c2c2'
SURFACE = '#ffffff'

DATASETS_CN = {'tox21': 'Tox21', 'sider': 'SIDER', 'muv': 'MUV'}

LABELS = {
    'zh': {
        'view': ['结构视图', '元素视图', '序列视图'],
        'left': '平均融合权重 $\\alpha$ 随训练的变化',
        'right': '逐分子权重的标准差（= 动态性的直接度量）',
        'x': '训练 episode',
        'yl': '平均融合权重 $\\alpha$',
        'xr': '逐分子 $\\alpha$ 标准差',
        'note': '标准差趋于 0 ⇒ 门控输出退化为常数 one-hot ⇒ 模型不再动态；'
                '上排可见 α 向某一个视图塌缩（Tox21/SIDER → 元素视图，MUV → 序列视图）',
        'fig_title': '三视图门控的坍塌轨迹',
        'fig_sub': '上排：平均权重随训练漂移；下排：逐分子离散度同步塌缩，'
                   '说明最终退化并非"任务偏好"而是 softmax 饱和',
    },
    'en': {
        'view': ['Structure view', 'Element view', 'Sequence view'],
        'left': 'Mean fusion weight $\\alpha$ over training',
        'right': 'Per-molecule std of $\\alpha$ (direct measure of dynamism)',
        'x': 'training episode',
        'yl': 'Mean fusion weight $\\alpha$',
        'xr': 'Per-molecule std of $\\alpha$',
        'note': 'std → 0 means the gate output degenerates to a constant one-hot; '
                'the surviving view differs per dataset (Tox21/SIDER → element, MUV → sequence)',
        'fig_title': 'Collapse trajectory of the tri-view gate',
        'fig_sub': 'Top: mean weights drift over training; bottom: the per-molecule '
                   'spread collapses too, showing saturation rather than task preference',
    },
}


def re_ep(tag):
    """'ep200' → 200；'final' → None。"""
    if tag.startswith('ep'):
        return int(tag[2:])
    return None


def parse_rows(data):
    """把 rows 解析成 (xs, mean, std)，并把 'final' 合并到同 episode。"""
    rows = data['rows']
    xs, keep, last_x = [], [], None
    for r in rows:
        m = re_ep(r['ckpt'])
        x = float(m) if m is not None else (last_x if last_x is not None
                                           else float(len(xs) * 200 + 200))
        if xs and abs(xs[-1] - x) < 1e-9:
            keep[-1] = r          # 同一 episode：保留后测的那次
        else:
            xs.append(x)
            keep.append(r)
        last_x = x
    xs = np.asarray(xs, dtype=float)
    mean = np.array([r['mean'] for r in keep])
    std = np.array([r['std'] for r in keep])
    return xs, mean, std


def style(ax, ylab, L, show_xlabel=True):
    ax.set_ylabel(ylab, color=INK_SECONDARY, fontsize=9)
    if show_xlabel:
        ax.set_xlabel(L['x'], color=INK_SECONDARY, fontsize=9)
    ax.grid(True, color=GRIDLINE, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=0)
    ax.set_facecolor(SURFACE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', required=True, nargs='+',
                        help='测量结果 JSON（可给多个，每个数据集一个）')
    parser.add_argument('--out', default=os.path.join(FIGURE_DIR, 'alpha_trajectory.png'))
    parser.add_argument('--lang', default='zh', choices=['zh', 'en'])
    parser.add_argument('--dpi', default=300, type=int)
    args = parser.parse_args()

    # 字体
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ['Noto Sans CJK JP', 'Droid Sans Fallback', 'Source Han Sans SC']:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            break

    L = LABELS[args.lang]

    paths = []
    for p in args.json:
        paths.extend(sorted(glob.glob(p)) if any(c in p for c in '*?[') else [p])
    datas = []
    for p in paths:
        with open(p, encoding='utf-8') as f:
            datas.append(json.load(f))
    if not datas:
        print('没有可用的 JSON')
        return

    n = len(datas)
    fig, axes = plt.subplots(2, n, figsize=(4.9 * n + 1.6, 7.4), facecolor=SURFACE,
                             squeeze=False)

    for c, data in enumerate(datas):
        xs, mean, std = parse_rows(data)
        ds = data['dataset']
        axL, axR = axes[0, c], axes[1, c]

        for v in range(3):
            axL.plot(xs, mean[:, v], color=SERIES_COLORS[v], linewidth=2,
                     marker='o', markersize=5.5, markeredgecolor=SURFACE,
                     markeredgewidth=1.2, solid_capstyle='round', zorder=3 + v)
            axR.plot(xs, std[:, v], color=SERIES_COLORS[v], linewidth=2,
                     marker='o', markersize=5.5, markeredgecolor=SURFACE,
                     markeredgewidth=1.2, solid_capstyle='round', zorder=3 + v)

        # 末点的注释（哪一视图吃掉了全部权重）
        dom = int(np.argmax(mean[-1]))
        if mean[-1, dom] > 0.9:
            axL.annotate('%s %.2f' % (L['view'][dom], mean[-1, dom]),
                         xy=(xs[-1], mean[-1, dom]),
                         xytext=(-4, 9), textcoords='offset points',
                         color=SERIES_COLORS[dom], fontsize=8.5, fontweight='semibold',
                         ha='right', zorder=9,
                         path_effects=[pe.withStroke(linewidth=2.6, foreground=SURFACE)])

        axL.set_ylim(-0.03, 1.06)
        axL.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        axR.set_yscale('log')
        axR.set_ylim(1e-7, 1.0)
        style(axL, L['yl'] if c == 0 else '', L)
        style(axR, L['xr'] if c == 0 else '', L)

        # 列标题 = 数据集名
        axL.set_title('%s（task %d）' % (DATASETS_CN.get(ds, ds.upper()), data['task']),
                      color=INK_PRIMARY, fontsize=11, pad=10, fontweight='semibold',
                      loc='left')

    # 图例（共用）
    handles = [Line2D([0], [0], color=SERIES_COLORS[v], linewidth=2,
                      marker='o', markersize=5.5, markeredgecolor=SURFACE,
                      markeredgewidth=1.2, label=L['view'][v]) for v in range(3)]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.99, 0.985),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
               handlelength=1.8, columnspacing=1.8)

    fig.text(0.008, 0.012, L['note'], color=INK_SECONDARY, fontsize=8.5,
             ha='left', va='bottom')
    fig.suptitle(L['fig_title'], color=INK_PRIMARY, fontsize=13,
                 fontweight='semibold', x=0.008, ha='left', y=0.985)
    fig.text(0.008, 0.938, L['fig_sub'], color=INK_SECONDARY, fontsize=8.5,
             ha='left', va='top')

    fig.tight_layout(rect=[0, 0.035, 1, 0.915])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE)
    fig.savefig(os.path.splitext(args.out)[0] + '.pdf', facecolor=SURFACE)
    print('图片已保存：%s (+ .pdf)' % args.out)


if __name__ == '__main__':
    main()
