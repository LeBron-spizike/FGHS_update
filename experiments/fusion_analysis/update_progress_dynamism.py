#!/usr/bin/env python
"""把采集到的融合权重统计**自动回填**进 ``progress.md``。

读取 ``outputs/weights/*.npz``（终态）与 ``outputs/weights_ep200/*.npz``（早期快照），
现算每个数据集的动态性统计量，然后替换 ``progress.md`` 里
``<!-- BEGIN:FINAL_DYNAMISM_TABLE -->`` 与
``<!-- END:FINAL_DYNAMISM_TABLE -->`` 之间的内容。

这样文档里的数字永远与实际数据一致，不存在"文档写的是短训练的旧值"的问题。

用法
----
    python update_progress_dynamism.py
    python update_progress_dynamism.py --progress ../../progress.md
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import DATASETS, DATASETS_CN, PROJECT_ROOT, VIEW_NAMES_CN  # noqa: E402

BEGIN = '<!-- BEGIN:FINAL_DYNAMISM_TABLE -->'
END = '<!-- END:FINAL_DYNAMISM_TABLE -->'


def entropy(p, axis=-1):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def stats_for_dir(weight_dir):
    """{dataset: {...}}，来自该目录下全部 npz。"""
    out = {}
    for path in sorted(glob.glob(os.path.join(weight_dir, '*.npz'))):
        with np.load(path, allow_pickle=False) as f:
            ds = str(f['dataset'])
            a = f['alphas']
        if a.size == 0:
            continue
        a = a.reshape(-1, a.shape[-1])          # [n_mol, 3]
        m = a.mean(axis=0)
        e = entropy(a, axis=1)
        dom = np.bincount(a.argmax(axis=1), minlength=a.shape[1]) / len(a)
        prev = out.get(ds)
        if prev is None:
            out[ds] = {'mean': m.tolist(), 'H': float(entropy(m)),
                       'ent_mean': float(e.mean()), 'ent_std': float(e.std()),
                       'dom': dom.tolist(), 'n_mol': int(len(a))}
        else:
            # 多个 seed：按分子数加权合并
            n0, n1 = prev['n_mol'], len(a)
            tot = n0 + n1
            prev['mean'] = [(x * n0 + y * n1) / tot
                            for x, y in zip(prev['mean'], m.tolist())]
            prev['ent_mean'] = (prev['ent_mean'] * n0 + e.mean() * n1) / tot
            prev['dom'] = [(x * n0 + y * n1) / tot
                           for x, y in zip(prev['dom'], dom.tolist())]
            prev['n_mol'] = tot
    return out


def fmt(v, nd=4):
    return ('%.' + str(nd) + 'f') % v


def build_table(final_stats, early_stats):
    lines = []
    lines.append('| 数据集 | 训练长度 | 平均 $\\alpha$（结构/元素/序列） | '
                 '$H(\\bar\\alpha)$（上限 1.099） | 逐分子熵 均值±std | '
                 'argmax 主导的分子占比（结构/元素/序列） |')
    lines.append('|---|---|---|---:|---:|---|')
    for ds in DATASETS:
        s = final_stats.get(ds)
        if s is None:
            continue
        name = DATASETS_CN.get(ds, ds)
        lines.append('| %s | **1000 ep** | %s | **%s** | **%s ± %s** | %s |' % (
            name, ' / '.join(fmt(x, 3) for x in s['mean']),
            fmt(s['H'], 4), fmt(s['ent_mean'], 4), fmt(s['ent_std'], 4),
            ' / '.join(fmt(x, 3) for x in s['dom'])))
        e = early_stats.get(ds)
        if e is not None:
            lines.append('| %s | 200 ep（对照） | %s | %s | %s ± %s | %s |' % (
                name, ' / '.join(fmt(x, 3) for x in e['mean']),
                fmt(e['H'], 4), fmt(e['ent_mean'], 4), fmt(e['ent_std'], 4),
                ' / '.join(fmt(x, 3) for x in e['dom'])))
    return '\n'.join(lines)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress', default=os.path.join(PROJECT_ROOT, 'progress.md'))
    parser.add_argument('--final_dir', default=os.path.join(here, 'outputs/weights'))
    parser.add_argument('--early_dir', default=os.path.join(here, 'outputs/weights_ep200'))
    args = parser.parse_args()

    final_stats = stats_for_dir(args.final_dir)
    early_stats = stats_for_dir(args.early_dir)

    if not final_stats:
        print('没有可用的终态数据（%s），跳过回填' % args.final_dir)
        return

    table = build_table(final_stats, early_stats)

    with open(args.progress, encoding='utf-8') as f:
        text = f.read()
    if BEGIN not in text or END not in text:
        print('progress.md 里找不到标记块，跳过回填')
        return

    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    new_text = head + BEGIN + '\n' + table + '\n' + END + tail

    with open(args.progress, 'w', encoding='utf-8') as f:
        f.write(new_text)

    print('已回填 progress.md 的动态性统计表：')
    print(table)


if __name__ == '__main__':
    main()
