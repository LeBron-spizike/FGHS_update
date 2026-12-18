#!/usr/bin/env python
"""绘制三视图动态融合权重分布图。

产出三联图（对应参考图中 A / B / C 三个面板的语义）：

* **Panel A —— 逐任务视图偏好（雷达图）**
  每个数据集一张雷达图，轴为该数据集的 meta-test 任务，三条折线为
  结构 / 元素 / 序列三视图在每个任务上的平均融合权重 α。

* **Panel B —— 逐分子权重分布（小提琴图）**
  展示 α 在 **单个分子** 层面的分布。分布越宽说明融合越"动态"
  （逐样本自适应），越窄说明越接近固定权重。

* **Panel C —— 视图贡献热力图**
  行 = 三视图，列 = 全部 meta-test 任务（按数据集分组），
  单元格 = 平均融合权重 α。

用法
----
    python plot_fusion_weights.py                       # 用默认目录下的全部 npz
    python plot_fusion_weights.py --lang en             # 英文标签
    python plot_fusion_weights.py --out figures/fusion_weights.png
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                        # noqa: E402
import matplotlib.patheffects as pe                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import (                            # noqa: E402
    DATASETS, DATASETS_CN, FIGURE_DIR, NUM_VIEWS, VIEW_NAMES, WEIGHT_DIR,
    load_weights,
)

# =====================================================================
# 设计令牌（取自 dataviz 参考调色板，已通过 validate_palette.js 校验）
#   分类槽 1/2/3 = 蓝 / 橙 / 青 —— 三视图
#   三槽在 light 模式下 all-pairs 校验全通过
#     最差 CVD ΔE 12.6 (deutan)、正常视觉 ΔE 23.0
#   对比度 WARN（橙/青 < 3:1）→ 必须配可见标签（本图用图例 + 直接标注）
# =====================================================================
SERIES_COLORS = ['#257de0', '#f47230', '#00b894']          # 分类槽 1/2/3
SEQUENTIAL_BLUE = [                                      # 顺序色阶（单色相，浅→深）
    '#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1',
    '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be',
    '#1757ac', '#0f4a96', '#0e3d7e',
]
INK_PRIMARY = '#191919'
INK_SECONDARY = '#666666'
GRIDLINE = '#e7e7e7'
BASELINE = '#c2c2c2'
SURFACE = '#ffffff'

CJK_FONTS = ['Noto Sans CJK JP', 'Droid Sans Fallback', 'Source Han Sans SC',
             'WenQuanYi Zen Hei', 'AR PL UMing CN']

LABELS = {
    'zh': {
        'panel_a': 'Panel A  ·  逐任务视图偏好（meta-test 任务上的平均融合权重）',
        'panel_b': 'Panel B  ·  逐分子融合权重分布',
        'panel_c': 'Panel C  ·  三视图贡献热力图',
        'views': ['结构视图', '元素视图', '序列视图'],
        'view_short': ['结构', '元素', '序列'],
        'radar_title': '{ds}（{n} 任务）',
        'n_tasks': '个任务',
        'alpha': '融合权重 $\\alpha$',
        'uniform': '均匀分配 1/3',
        'cbar': '平均融合权重 $\\alpha$',
        'task': 'meta-test 任务',
        'mol': 'query 分子数',
        'mean': '均值',
        'fig_title': '三视图动态融合权重分布（{datasets}）',
        'fig_sub': 'KRGTS · 门控权重 $\\alpha$ 逐样本自适应；'
                   '小提琴宽度 = 该 α 取值上的分子数，分布越宽 ⇒ 融合越动态',
    },
    'en': {
        'panel_a': 'Panel A  ·  Per-task view preference (mean fusion weight on meta-test tasks)',
        'panel_b': 'Panel B  ·  Per-molecule fusion weight distribution',
        'panel_c': 'Panel C  ·  Tri-view contribution heatmap',
        'views': ['Structure view', 'Element view', 'Sequence view'],
        'view_short': ['Struct', 'Elem', 'Seq'],
        'radar_title': '{ds} ({n} tasks)',
        'n_tasks': 'tasks',
        'alpha': 'Fusion weight $\\alpha$',
        'uniform': 'uniform 1/3',
        'cbar': 'Mean fusion weight $\\alpha$',
        'task': 'meta-test task',
        'mol': '# query molecules',
        'mean': 'mean',
        'fig_title': 'Tri-view dynamic fusion weight distribution ({datasets})',
        'fig_sub': 'KRGTS · gate weights $\\alpha$ adapt per sample; '
                   'violin width = number of molecules at that $\\alpha$ '
                   '(wider spread ⇒ more dynamic)',
    },
}


def setup_fonts(lang):
    """挑一个可用的字体；中文标签需要 CJK 字体，否则回退到英文。"""
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_FONTS:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            if lang == 'zh':
                return 'zh'
            break
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return 'en'


def load_all(weight_dir, n_support=None):
    """读取目录下全部 ``.npz``，按 (dataset, n_support) 分组。"""
    if not os.path.isdir(weight_dir):
        raise SystemExit('找不到权重目录：%s' % weight_dir)
    groups = {}
    for name in sorted(os.listdir(weight_dir)):
        if not name.endswith('.npz'):
            continue
        data = load_weights(os.path.join(weight_dir, name))
        if n_support is not None and data['n_support'] != n_support:
            continue
        key = (data['dataset'], data['n_support'])
        groups.setdefault(key, []).append(data)
    if not groups:
        raise SystemExit('目录里没有 .npz 权重文件：%s' % weight_dir)
    return groups


MAX_PANELS = 3          # 图形布局固定 3 个面板


def select_groups(groups, n_support=None):
    """为每个数据集挑一个 shot 设置。

    同一数据集可能同时存在 1-shot 与 10-shot 的结果；本图每个数据集只画一组，
    优先取 ``n_support`` 指定的 shot，否则取数值最小的那一组。
    返回顺序固定为 tox21 / sider / muv。
    """
    picked = []
    for ds in DATASETS:
        cands = sorted([k for k in groups if k[0] == ds], key=lambda k: k[1])
        if n_support is not None:
            cands = [k for k in cands if k[1] == n_support]
        if cands:
            picked.append(cands[0])
    # 布局固定为 3 个面板（tox21 / sider / muv），多余的直接忽略
    return picked[:MAX_PANELS]


def merge_group(runs):
    """把同 (dataset, shot) 的多个 seed 合并。

    返回 ``task_ids`` 与 ``alphas [n_task, n_mol, 3]``（沿分子维拼接）。
    """
    task_ids = runs[0]['task_ids']
    for r in runs[1:]:
        assert list(r['task_ids']) == list(task_ids), '不同 seed 的任务集合不一致'
    alphas = np.concatenate([r['alphas'] for r in runs], axis=1)
    if alphas.size == 0:
        raise SystemExit(
            '%s(%d-shot) 没有采集到融合权重 —— 采集时是否用了 --use_seq_view 0？'
            % (runs[0]['dataset'], runs[0]['n_support'])
        )
    return task_ids, alphas


# =====================================================================
# Panel A —— 雷达图
# =====================================================================
def draw_radar(ax, task_ids, alphas, L, ds_label, n_shot):
    """在极坐标轴上画某数据集各任务的三视图平均融合权重。"""
    n_task = len(task_ids)
    angles = np.linspace(0, 2 * np.pi, n_task, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)          # 第一个任务放在正上方
    ax.set_theta_direction(-1)

    # 网格与轴：细实线、后退（recessive）
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([])
    ax.set_rlabel_position(180)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, linestyle='-')
    ax.xaxis.grid(True, color=GRIDLINE, linewidth=0.8, linestyle='-')
    ax.spines['polar'].set_color(BASELINE)
    ax.spines['polar'].set_linewidth(0.8)
    ax.set_facecolor(SURFACE)
    ax.tick_params(axis='x', colors=INK_SECONDARY, labelsize=7.5, pad=2)

    # 轴标签（任务名）
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(['T%d' % (i + 1) for i in range(n_task)],
                       color=INK_SECONDARY, fontsize=7.5)

    means = alphas.mean(axis=1)              # [n_task, 3]
    for v in range(NUM_VIEWS):
        vals = means[:, v]
        closed = np.concatenate([vals, vals[:1]])
        ax.plot(angles, closed, color=SERIES_COLORS[v], linewidth=1.8,
                solid_capstyle='round', solid_joinstyle='round', zorder=3 + v)
        ax.plot(angles[:-1], vals, marker='o', markersize=4.5,
                color=SERIES_COLORS[v], markeredgecolor=SURFACE,
                markeredgewidth=1.0, linestyle='none', zorder=6 + v)

    # 直接标注：把视图名标在该视图半径最大的顶点（带同色圆点做身份标识）。
    # 标注位置先全部算好，再统一做径向避让 —— 同一角度上的两个标注沿半径错开。
    cands = []
    for v in range(NUM_VIEWS):
        vals = means[:, v]
        idx = int(np.argmax(vals))
        ang = angles[idx]
        cands.append({
            'v': v, 'idx': idx, 'ang': ang,
            'ang_deg': np.degrees(ang) % 360,
            'r': float(vals[idx]),
        })

    placed = []
    for c in sorted(cands, key=lambda c: -c['r']):
        offset, tries = 0.09, 0
        # 角度太近就沿半径外推；注意循环必须有界，否则条件恒真会死循环
        while (any(min(abs(c['ang_deg'] - p['ang_deg']),
                       360 - abs(c['ang_deg'] - p['ang_deg'])) < 26 for p in placed)
               and tries < 8):
            offset += 0.06
            tries += 1
        c['r_text'] = min(c['r'] + offset, 0.97)
        placed.append(c)

    for c in placed:
        # theta_offset=π/2、方向=-1 ⇒ 屏幕坐标 (sin θ, cos θ)
        sx, sy = np.sin(c['ang']), np.cos(c['ang'])
        ha = 'left' if sx > 0.25 else ('right' if sx < -0.25 else 'center')
        va = 'bottom' if sy > 0.25 else ('top' if sy < -0.25 else 'center')
        ax.plot([c['ang']], [c['r']], marker='o', markersize=4.5,
                color=SERIES_COLORS[c['v']], markeredgecolor=SURFACE,
                markeredgewidth=1.0, linestyle='none', zorder=9)
        ax.text(c['ang'], c['r_text'], L['view_short'][c['v']], color=INK_SECONDARY,
                fontsize=7.5, ha=ha, va=va, zorder=10,
                path_effects=[pe.withStroke(linewidth=2.6, foreground=SURFACE)])

    # 数据集名与任务数标在圆心（雷达图内部空白区），避免与面板标题抢位置
    halo = [pe.withStroke(linewidth=3.0, foreground=SURFACE)]
    ax.text(0.5, 0.52, ds_label, transform=ax.transAxes, ha='center', va='center',
            color=INK_PRIMARY, fontsize=10, fontweight='semibold', zorder=11,
            path_effects=halo)
    ax.text(0.5, 0.44, '%d %s' % (n_task, L['n_tasks']),
            transform=ax.transAxes, ha='center', va='center',
            color=INK_SECONDARY, fontsize=7.5, zorder=11, path_effects=halo)


# =====================================================================
# Panel B —— 小提琴图
# =====================================================================
def draw_violin(ax, alphas, ds_label, L, show_ref_label=True):
    """每个数据集：三个视图的逐分子 α 分布。"""
    flat = alphas.reshape(-1, NUM_VIEWS)
    data = [flat[:, v] for v in range(NUM_VIEWS)]

    parts = ax.violinplot(data, positions=range(NUM_VIEWS), widths=0.72,
                           showmeans=True, showextrema=False, showmedians=False)
    for v, body in enumerate(parts['bodies']):
        body.set_facecolor(SERIES_COLORS[v])
        body.set_edgecolor(SERIES_COLORS[v])
        body.set_alpha(0.62)
        body.set_linewidth(1.2)
    # 均值标记（身份由颜色承载，数值不重复标注）
    means = flat.mean(axis=0)
    for v in range(NUM_VIEWS):
        ax.plot([v], [means[v]], marker='o', markersize=5,
                color=SERIES_COLORS[v], markeredgecolor=SURFACE,
                markeredgewidth=1.2, linestyle='none', zorder=5)

    # 参考线：均匀分配 1/3（虚线 + 名称，虚线仅用于参考线，网格一律实线）
    ax.axhline(1 / 3, color=INK_SECONDARY, linewidth=1.0, linestyle=(0, (6, 4)),
               zorder=1)
    if show_ref_label:
        ax.text(-0.52, 1 / 3 + 0.025, L['uniform'], color=INK_SECONDARY,
                fontsize=7, ha='left', va='bottom', zorder=6,
                path_effects=[pe.withStroke(linewidth=2.4, foreground=SURFACE)])

    ax.set_xticks(range(NUM_VIEWS))
    ax.set_xticklabels(L['view_short'], color=INK_SECONDARY, fontsize=8)
    ax.set_xlim(-0.6, NUM_VIEWS - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0', '.25', '.5', '.75', '1'], color=INK_SECONDARY, fontsize=7.5)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.set_facecolor(SURFACE)
    # 数据集名与分子数标在图内右上角，避免与面板标题抢位置
    ax.text(0.98, 0.97, '%s · %d %s' % (ds_label, flat.shape[0], L['mol']),
            transform=ax.transAxes, ha='right', va='top',
            color=INK_PRIMARY, fontsize=9, zorder=6)


# =====================================================================
# Panel C —— 热力图
# =====================================================================
def draw_heatmap(ax, order, L, show_ylabels=True):
    """行 = 三视图，列 = 全部 meta-test 任务（按数据集分组）。"""
    # order 中每个 m 的形状是 [n_task, 3]（行=任务，列=视图）；
    # 先沿任务维拼接，再转置成 imshow 需要的 [3, n_task_total]。
    matrix = np.concatenate([m for _, _, m in order], axis=0).T
    n_col = matrix.shape[1]

    cmap = LinearSegmentedColormap.from_list('seq_blue', SEQUENTIAL_BLUE)
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0,
                   aspect='auto', interpolation='nearest')

    # 单元格数值标注（同时充当表格视图）
    for i in range(NUM_VIEWS):
        for j in range(n_col):
            v = matrix[i, j]
            ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=6.4,
                    color='#ffffff' if v > 0.55 else INK_PRIMARY)

    # 列标签 = 任务名，按数据集分组
    ticks, ticklabels, group_bounds = [], [], []
    col = 0
    for ds, task_ids, _ in order:
        group_bounds.append((col, col + len(task_ids) - 1, ds))
        for k, tid in enumerate(task_ids):
            ticks.append(col + k)
            ticklabels.append('T%d' % (k + 1))
        col += len(task_ids)
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, color=INK_SECONDARY, fontsize=6.6)
    ax.set_yticks(range(NUM_VIEWS))
    ax.set_yticklabels(L['views'] if show_ylabels else [''] * NUM_VIEWS,
                       color=INK_SECONDARY, fontsize=8)
    ax.tick_params(axis='both', length=0)
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(False)

    # 数据集分组分隔线 + 组名
    for start, end, ds in group_bounds:
        if start > 0:
            ax.axvline(start - 0.5, color=SURFACE, linewidth=2.4)
        ax.text((start + end) / 2.0, -0.62, DATASETS_CN.get(ds, ds),
                ha='center', va='bottom', color=INK_PRIMARY, fontsize=9)
    ax.set_xlim(-0.5, n_col - 0.5)
    ax.set_ylim(NUM_VIEWS - 0.5, -0.95)

    cb = ax.figure.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cb.set_label(L['cbar'], color=INK_SECONDARY, fontsize=8)
    cb.ax.tick_params(labelsize=7.5, colors=INK_SECONDARY, length=0)
    cb.outline.set_visible(False)


# =====================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weight_dir', default=WEIGHT_DIR)
    parser.add_argument('--out', default=os.path.join(FIGURE_DIR, 'fusion_weights.png'))
    parser.add_argument('--lang', default='zh', choices=['zh', 'en'])
    parser.add_argument('--n_support', default=None, type=int,
                        help='只画某个 shot 设置')
    parser.add_argument('--dpi', default=300, type=int)
    parser.add_argument('--csv', default=None, type=str,
                        help='同时导出一份表格视图 (CSV)')
    args = parser.parse_args()

    resolved = setup_fonts(args.lang)
    L = LABELS[resolved]
    print('语言：%s（%s）' % (resolved, 'CJK font found' if resolved == 'zh'
                              else 'no CJK font -> English fallback'))

    groups = load_all(args.weight_dir, args.n_support)
    # 固定数据集顺序：tox21 / sider / muv；每个数据集只取一个 shot 设置
    keys = select_groups(groups, args.n_support)
    print('数据集：%s' % ', '.join('%s(%d-shot, %d seed)' % (k[0], k[1], len(groups[k]))
                                  for k in keys))

    fig = plt.figure(figsize=(15.5, 11.0), facecolor=SURFACE)
    gs = fig.add_gridspec(
        3, 3, height_ratios=[1.05, 0.95, 1.05],
        hspace=0.42, wspace=0.30,
        left=0.055, right=0.965, top=0.845, bottom=0.075,
    )

    def panel_label(fig, gs, row, text, dy=0.016):
        """把面板标题放在该行网格的上沿之上（位置由 gridspec 推出，不写死）。"""
        y = gs[row, 0].get_position(fig).y1 + dy
        fig.text(0.055, y, text, color=INK_PRIMARY, fontsize=11,
                 ha='left', va='bottom', fontweight='semibold')

    # ---------- Panel A：雷达图 ----------
    axA = fig.add_subplot(gs[0, :], projection='polar')
    axA.remove()
    sub = gs[0, :].subgridspec(1, len(keys), wspace=0.34 if len(keys) >= 3 else 0.16)
    for c, key in enumerate(keys):
        ds, n_shot = key
        task_ids, alphas = merge_group(groups[key])
        ax = fig.add_subplot(sub[0, c], projection='polar')
        draw_radar(ax, task_ids, alphas, L, DATASETS_CN.get(ds, ds), n_shot)
    panel_label(fig, gs, 0, L['panel_a'], dy=0.052)

    # ---------- Panel B：小提琴图 ----------
    subB = gs[1, :].subgridspec(1, len(keys), wspace=0.22 if len(keys) >= 3 else 0.12)
    for c, key in enumerate(keys):
        ds, n_shot = key
        task_ids, alphas = merge_group(groups[key])
        ax = fig.add_subplot(subB[0, c])
        draw_violin(ax, alphas, DATASETS_CN.get(ds, ds), L, show_ref_label=(c == 0))
    panel_label(fig, gs, 1, L['panel_b'], dy=0.014)

    # ---------- Panel C：热力图 ----------
    order = []
    for key in keys:
        ds, n_shot = key
        task_ids, alphas = merge_group(groups[key])
        order.append((ds, task_ids, alphas.mean(axis=1)))
    axC = fig.add_subplot(gs[2, :])
    draw_heatmap(axC, order, L)
    panel_label(fig, gs, 2, L['panel_c'], dy=0.022)

    # ---------- 图例（≥2 个系列必须有图例）----------
    handles = [Line2D([0], [0], color=SERIES_COLORS[v], linewidth=2,
                      marker='o', markersize=5, markeredgecolor=SURFACE,
                      markeredgewidth=1.0, label=L['views'][v])
               for v in range(NUM_VIEWS)]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.965, 0.965),
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_SECONDARY,
               handlelength=1.6, columnspacing=1.6)

    # 标题里只列实际存在的数据集，避免画 2 个数据集时还写着 MUV
    ds_names = ' / '.join(DATASETS_CN.get(k[0], k[0]) for k in keys)
    title = L['fig_title'].format(datasets=ds_names)
    fig.suptitle(title, color=INK_PRIMARY, fontsize=13.5,
                 fontweight='semibold', x=0.055, ha='left', y=0.982)
    fig.text(0.055, 0.955, L['fig_sub'], color=INK_SECONDARY, fontsize=8.5,
             ha='left', va='top')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE, bbox_inches='tight')
    fig.savefig(os.path.splitext(args.out)[0] + '.pdf', facecolor=SURFACE,
                bbox_inches='tight')
    print('图片已保存：%s (+ .pdf)' % args.out)

    # ---------- 表格视图 ----------
    if args.csv:
        import csv as csv_mod
        with open(args.csv, 'w', newline='') as f:
            w = csv_mod.writer(f)
            w.writerow(['dataset', 'n_support', 'task', 'view', 'mean_alpha',
                        'std_alpha', 'n_molecules'])
            for key in keys:
                ds, n_shot = key
                task_ids, alphas = merge_group(groups[key])
                for i, tid in enumerate(task_ids):
                    for v in range(NUM_VIEWS):
                        col = alphas[i, :, v]
                        w.writerow([ds, n_shot, int(tid), VIEW_NAMES[v],
                                    '%.4f' % col.mean(), '%.4f' % col.std(),
                                    len(col)])
        print('表格已保存：%s' % args.csv)


if __name__ == '__main__':
    main()
