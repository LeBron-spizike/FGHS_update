#!/usr/bin/env python
"""把采集到的融合权重统计汇总成论文可直接用的表格。

直接读 ``outputs/weights/*.npz`` 里的**逐分子 α**（而不是 summary json），
所有统计量都在这里现算 —— 这样无论数据是哪个版本的采集脚本产出的都能用。

输出：
1. 终端里的 markdown 表；
2. 可选写出的 markdown 文件（``--out``），方便直接粘进论文。

用法
----
    python summarize_results.py
    python summarize_results.py --weight_dir outputs/weights --out outputs/figures/fusion_summary.md
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import (                            # noqa: E402
    DATASETS, DATASETS_CN, VIEW_NAMES_CN, load_weights,
)

VIEW_ORDER = list(VIEW_NAMES_CN)          # 结构 / 元素 / 序列


def _entropy(p, axis=-1):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def load_and_merge(weight_dir):
    """读取全部 npz，按 (dataset, n_support) 归并多个 seed（沿分子维拼接）。"""
    groups = {}
    for path in sorted(glob.glob(os.path.join(weight_dir, '*.npz'))):
        d = load_weights(path)
        key = (d['dataset'], d['n_support'])
        groups.setdefault(key, []).append(d)

    merged = []
    for key in sorted(groups.keys(),
                      key=lambda k: (DATASETS.index(k[0]) if k[0] in DATASETS else 99,
                                     k[1])):
        runs = groups[key]
        alphas = np.concatenate([r['alphas'] for r in runs], axis=1)   # [n_task, n_mol, 3]
        flat = alphas.reshape(-1, alphas.shape[-1])
        if flat.size == 0:
            continue

        mean_alpha = flat.mean(axis=0)
        std_alpha = flat.std(axis=0)
        mol_entropy = _entropy(flat, axis=1)
        dom = np.bincount(flat.argmax(axis=1), minlength=flat.shape[1]) / len(flat)

        merged.append({
            'dataset': key[0],
            'n_support': key[1],
            'seeds': len(runs),
            'n_tasks': alphas.shape[0],
            'n_molecules': int(len(flat)),
            'mean_alpha': {VIEW_ORDER[v]: float(mean_alpha[v])
                           for v in range(flat.shape[1])},
            'std_alpha': {VIEW_ORDER[v]: float(std_alpha[v])
                          for v in range(flat.shape[1])},
            'dynamism': {
                'entropy_of_mean_alpha': float(_entropy(mean_alpha)),
                'per_molecule_entropy_mean': float(mol_entropy.mean()),
                'per_molecule_entropy_std': float(mol_entropy.std()),
                'dominant_view_ratio': {VIEW_ORDER[v]: float(dom[v])
                                        for v in range(flat.shape[1])},
            },
        })
    return merged


def build_table(rows):
    lines = []
    lines.append('| 数据集 | shot | seeds | 任务数 | 分子数 | α_结构 | α_元素 | α_序列 '
                 '| H(ᾱ) | 逐分子熵 均±std | 主导视图占比 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for r in rows:
        d = r['dynamism']
        dom = d['dominant_view_ratio']
        dom_txt = ' / '.join('%.2f' % dom[v] for v in VIEW_ORDER)
        lines.append(
            '| %s | %d | %d | %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f ± %.3f | %s |'
            % (DATASETS_CN.get(r['dataset'], r['dataset']), r['n_support'],
               r['seeds'], r['n_tasks'], r['n_molecules'],
               r['mean_alpha'][VIEW_ORDER[0]], r['mean_alpha'][VIEW_ORDER[1]],
               r['mean_alpha'][VIEW_ORDER[2]],
               d['entropy_of_mean_alpha'],
               d['per_molecule_entropy_mean'], d['per_molecule_entropy_std'],
               dom_txt)
        )
    return '\n'.join(lines)


def build_task_table(rows, groups):
    """逐任务均值表：每个任务的 α（论文附录或正文表格用）。"""
    lines = []
    lines.append('| 数据集 | 任务 | α_结构 | α_元素 | α_序列 |')
    lines.append('|---|---:|---:|---:|---:|')
    for r in rows:
        for key, runs in groups.items():
            if key[0] != r['dataset'] or key[1] != r['n_support']:
                continue
            alphas = np.concatenate([x['alphas'] for x in runs], axis=1)
            means = alphas.mean(axis=1)                     # [n_task, 3]
            for i in range(means.shape[0]):
                lines.append('| %s | T%d | %.3f | %.3f | %.3f |'
                             % (DATASETS_CN.get(r['dataset'], r['dataset']), i + 1,
                                means[i, 0], means[i, 1], means[i, 2]))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weight_dir', default='outputs/weights')
    parser.add_argument('--out', default=None, help='写出的 markdown 文件路径')
    parser.add_argument('--per_task', action='store_true', help='额外输出逐任务均值表')
    args = parser.parse_args()

    rows = load_and_merge(args.weight_dir)
    if not rows:
        raise SystemExit('没找到 .npz 权重文件：%s' % args.weight_dir)

    table = build_table(rows)
    print(table)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        head = (
            '# 三视图动态融合权重统计\n\n'
            '| 指标 | 含义 |\n|---|---|\n'
            '| α_结构 / α_元素 / α_序列 | 三视图的平均融合权重（先对逐分子 α 求均值） |\n'
            '| H(ᾱ) | 平均权重分布的熵，上限 ln3 = 1.099；越大 = 整体偏好越集中 |\n'
            '| 逐分子熵 均±std | 单分子权重分布的熵；**std 越大 = 融合越随样本变化** |\n'
            '| 主导视图占比 | 每个视图作为 argmax 的分子比例（结构 / 元素 / 序列） |\n\n'
        )
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(head + table + '\n')
        print('\n已写出：%s' % args.out)


if __name__ == '__main__':
    main()
