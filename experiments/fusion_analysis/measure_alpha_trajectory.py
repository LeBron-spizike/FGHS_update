#!/usr/bin/env python
"""测量门控在训练过程中的**坍塌轨迹**。

用已有的里程碑 checkpoint（``outputs/ckpt_snapshots/*.pkl``）逐个测量
三视图的平均融合权重 α，看门控是**早期**就坍塌（优化初期的偶然落定）
还是**缓慢漂移**到坍塌（持续训练把某视图越推越远）。

两种情形指向完全不同的结论：
* 早期坍塌 → 门控在初始化后几步就落进了一个坏局部解（winner-take-all）；
* 缓慢漂移 → 门控确实在做取舍，但 softmax 的饱和让其它视图再也拿不回梯度。

用法
----
    python measure_alpha_trajectory.py --dataset tox21 --n_support 10
"""

import argparse
import glob
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import build_model_args, load_model, PROJECT_DATA_ROOT  # noqa: E402
from dataset import dataset_sampler                                        # noqa: E402
from meta_learner import MetaLearner                                       # noqa: E402


def measure(meta_learner, ckpt, task_id, n_support, n_query, max_mol):
    """在给定 checkpoint 上测一次 α，返回 (mean_alpha, per_mol_std)。"""
    from torch_geometric.data import Batch

    device = meta_learner.device
    model = meta_learner.maml.module
    model.load_state_dict(load_model(ckpt, map_location=device), strict=True)
    model.eval()

    s_data, q_data, s_id, _ = dataset_sampler(
        meta_learner.dataset, n_support, n_query, tgt_id=int(task_id), inductive=True
    )
    s_id = torch.LongTensor(s_id).to(device)
    s_data = Batch.from_data_list(s_data).to(device)

    if len(q_data) > max_mol:
        sel = np.random.choice(len(q_data), max_mol, replace=False)
        sel.sort()
        q_data = [q_data[i] for i in sel]
    q_batch = Batch.from_data_list(q_data).to(device)

    with torch.no_grad():
        sca_adj, gro_adj = meta_learner.compute_similarity_chunk(
            s_id, q_batch.id, meta_learner.args.rel_top_k
        )
        model(s_data, q_batch, sca_adj.to(device), gro_adj.to(device),
              torch.tensor([[int(task_id)]], device=device))
        alpha = model.last_view_alpha.detach().cpu().numpy()

    return alpha.mean(axis=0), alpha.std(axis=0), alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='tox21')
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--n_query', default=16, type=int)
    parser.add_argument('--max_mol', default=32, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--snap_dir', default=None)
    parser.add_argument('--json_out', default=None,
                        help='把测量结果存成 JSON（便于重复绘图而不必重测）')
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    snap_dir = args.snap_dir or os.path.join(here, 'outputs', 'ckpt_snapshots')

    ckpts = sorted(
        glob.glob(os.path.join(snap_dir, '%s_%dshot_ep*.pkl' % (args.dataset, args.n_support))),
        key=lambda p: int(re.search(r'ep(\d+)', p).group(1))
    )
    final = os.path.join(here, 'outputs', 'weights',
                         '%s_%dshot_seed0.pkl' % (args.dataset, args.n_support))
    if os.path.exists(final):
        ckpts.append(final)
    if not ckpts:
        print('找不到 checkpoint：%s' % snap_dir)
        return

    model_args = build_model_args({
        'dataset': args.dataset, 'data_root': PROJECT_DATA_ROOT,
        'n_support': args.n_support, 'n_query': args.n_query,
        'cuda': args.cuda, 'gpu': args.gpu,
    })
    device = torch.device('cuda:{}'.format(args.gpu)
                          if (torch.cuda.is_available() and args.cuda) else 'cpu')
    meta_learner = MetaLearner(model_args, device)
    task_id = int(meta_learner.test_task_range[0])

    print('=' * 74)
    print('门控坍塌轨迹  |  dataset=%s  task=%d  device=%s' % (
        args.dataset, task_id, device))
    print('=' * 74)
    print('%-14s %10s %10s %10s   %s' % (
        'checkpoint', 'α_结构', 'α_元素', 'α_序列', '逐分子 std (结构/元素/序列)'))

    rows = []
    for ck in ckpts:
        m, s, raw = measure(meta_learner, ck, task_id, args.n_support, args.n_query,
                             args.max_mol)
        tag = re.search(r'ep(\d+)', ck)
        label = 'ep%s' % tag.group(1) if tag else 'final'
        rows.append({'ckpt': label, 'mean': m.tolist(), 'std': s.tolist(),
                     'alphas': raw.tolist()})
        print('%-14s %10.6f %10.6f %10.6f   %.2e / %.2e / %.2e' % (
            label, m[0], m[1], m[2], s[0], s[1], s[2]))

    if args.json_out:
        import json
        with open(args.json_out, 'w') as f:
            json.dump({'dataset': args.dataset, 'task': task_id, 'rows': rows},
                      f, indent=2, ensure_ascii=False)
        print('\n已写出：%s' % args.json_out)


if __name__ == '__main__':
    main()
