#!/usr/bin/env python
"""对比基线 / 改进版的门控坍塌指标，输出 Markdown 表格。

指标（来自 collect_fusion_weights.py 落盘的 *_summary.json）：
  * dominant_ratio   : 主导视图占比的最大值，越大越单一视图垄断
  * per_mol_entropy  : 逐分子熵均值，越大越"逐样本动态"（最大 ln3≈1.0986）
  * entropy_of_mean_alpha : 平均权重分布的熵
  * mean_alpha       : 三视图平均权重

不绘制图片，避免把 episode 数写进图里。
"""

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'outputs', 'figures')
PAIRS = {
    'baseline': 'outputs/weights_{shot}shot_final',
    'improved': 'outputs/weights_{shot}shot_improved',
    'tuned': 'outputs/weights_{shot}shot_tuned',
}
DATASETS = ('tox21', 'sider', 'muv')
SHOTS = (10, 1)


def load(d, ds, shot):
    pat = os.path.join(HERE, PAIRS[d].format(shot=shot),
                       '%s_%dshot_seed0_summary.json' % (ds, shot))
    fs = glob.glob(pat)
    if not fs:
        return None
    with open(fs[0]) as f:
        return json.load(f)


def fmt_mean_alpha(s):
    if not s:
        return '-'
    ma = s['mean_alpha']
    return ' / '.join('%.3f' % ma[v] for v in ('结构视图', '元素视图', '序列视图'))


def row(shot, ds, key):
    s = load(key, ds, shot)
    if not s:
        return None
    dyn = s['dynamism']
    ratios = dyn['dominant_view_ratio']
    dom = max(ratios.values())
    return (
        '| %s | %d-shot | %s | %.4f | %.3f | %.3f | %s |'
        % (key, shot, ds, dyn['per_molecule_entropy_mean'],
           dom, dyn['entropy_of_mean_alpha'], fmt_mean_alpha(s))
    )


def main():
    lines = [
        '# 门控融合：基线 vs 改进（坍塌指标）',
        '',
        '> 数值取自各配置 `*_summary.json`。逐分子熵越接近 ln3≈1.099、主导视图占比越接近 1/3、'
        'max(α) 分布越分散，说明三视图融合越"动态"。',
        '',
        '| 版本 | 设置 | 数据集 | 逐分子熵(↑) | 主导视图占比(↓) | 平均权重熵 | 平均权重 结构/元素/序列 |',
        '|---|---|---|---|---|---|---|',
    ]
    for shot in SHOTS:
        for ds in DATASETS:
            for key in PAIRS:
                r = row(shot, ds, key)
                if r:
                    lines.append(r)

    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'gate_collapse_comparison.md')
    with open(out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\n对比表已保存：%s' % out)


if __name__ == '__main__':
    main()
