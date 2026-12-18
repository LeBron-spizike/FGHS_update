#!/usr/bin/env python
"""诊断三视图门控的坍塌：为什么 α 退化成单一视图。

做法：加载训练好的模型，在**真实推理路径**上跑一次前向，取出
  * 三个视图各自的嵌入范数 ‖z_struct‖ / ‖z_element‖ / ‖z_seq‖
  * 门控最后一层输出的**softmax 前 logits**（及其各维均值 / 极值）
  * 门控最后一层的权重与偏置

如果某个视图的嵌入范数远大于其它两个，第一层 Linear 的输出会被那一段
"占满"，ReLU 之后只剩那一支，softmax 于是退化成 one-hot —— 这是
**尺度失衡**导致的坍塌，与"该视图信息量更大"是两回事。

用法
----
    python diagnose_gate.py --ckpt outputs/weights/tox21_10shot_seed0.pkl \
        --dataset tox21 --n_support 10
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import build_model_args, load_model, PROJECT_DATA_ROOT  # noqa: E402
from dataset import dataset_sampler                                        # noqa: E402
from meta_learner import MetaLearner                                       # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True, type=str)
    parser.add_argument('--dataset', default='tox21')
    parser.add_argument('--task', default=None, type=int)
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--n_query', default=16, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    parser.add_argument('--gpu', default=0, type=int)
    args = parser.parse_args()

    model_args = build_model_args({
        'dataset': args.dataset, 'data_root': PROJECT_DATA_ROOT,
        'n_support': args.n_support, 'n_query': args.n_query,
        'cuda': args.cuda, 'gpu': args.gpu,
    })
    device = torch.device('cuda:{}'.format(args.gpu)
                          if (torch.cuda.is_available() and args.cuda) else 'cpu')

    meta_learner = MetaLearner(model_args, device)
    model = meta_learner.maml.module
    model.load_state_dict(load_model(args.ckpt, map_location=device), strict=True)
    model.eval()

    task_id = args.task if args.task is not None else int(meta_learner.test_task_range[0])
    s_data, q_data, s_id, _ = dataset_sampler(
        meta_learner.dataset, args.n_support, args.n_query,
        tgt_id=int(task_id), inductive=True
    )
    s_id = torch.LongTensor(s_id).to(device)

    from torch_geometric.data import Batch
    s_data = Batch.from_data_list(s_data).to(device)
    q_batch = Batch.from_data_list(q_data).to(device)

    # ---- 钩住融合模块的**输入**：正好就是三个视图的嵌入 ----
    # （mol_encoder 被结构视图和元素视图各调一次，用 forward_hook 区分不开；
    #   而 tri_view_fusion 的三个入参就是 z_struct / z_element / z_seq）
    captured = {}

    def pre_hook(_mod, inp):
        captured['z_struct'], captured['z_element'], captured['z_seq'] = (
            v.detach() for v in inp[:3]
        )

    handle = model.tri_view_fusion.register_forward_pre_hook(pre_hook)

    with torch.no_grad():
        sca_adj, gro_adj = meta_learner.compute_similarity_chunk(
            s_id, q_batch.id, model_args.rel_top_k
        )
        model(s_data, q_batch, sca_adj.to(device), gro_adj.to(device),
              torch.tensor([[int(task_id)]], device=device))

    handle.remove()

    # ---- 三视图嵌入范数 ----
    print('=' * 68)
    print('门控坍塌诊断  |  ckpt=%s  dataset=%s  task=%d' % (
        os.path.basename(args.ckpt), args.dataset, task_id))
    print('=' * 68)

    z_struct = captured.get('z_struct')
    z_element = captured.get('z_element')
    z_seq = captured.get('z_seq')

    print('\n【1】三视图嵌入的范数（最后一维 D=300）')
    names = [('结构 z_struct', z_struct), ('元素 z_element', z_element),
             ('序列 z_seq', z_seq)]
    for label, z in names:
        if z is None:
            continue
        n = z.norm(dim=-1)
        print('  %-16s ‖z‖ 均值=%8.4f  最小=%8.4f  最大=%8.4f' % (
            label, n.mean().item(), n.min().item(), n.max().item()))

    # ---- 门控 logits ----
    gate = model.tri_view_fusion.gate
    last = gate[-1]                       # Linear(300, 3)
    print('\n【2】门控最后一层 Linear(%d, 3)' % last.in_features)
    print('  权重 ‖W‖ per-output: %s' % np.round(
        last.weight.norm(dim=1).detach().cpu().numpy(), 4).tolist())
    print('  偏置 b           : %s' % np.round(
        last.bias.detach().cpu().numpy(), 4).tolist())

    with torch.no_grad():
        z_cat = torch.cat([z_struct, z_element, z_seq], dim=-1)
        h = gate[0](z_cat)
        h_act = gate[2](gate[1](h))       # ReLU 后
        logits = last(h_act)
        alpha = torch.softmax(logits, dim=-1)

    print('\n【3】softmax 前的 logits（每个输出维）')
    for v, label in enumerate(['结构', '元素', '序列']):
        col = logits[:, v]
        print('  %-4s 均值=%12.4f  最小=%12.4f  最大=%12.4f' % (
            label, col.mean().item(), col.min().item(), col.max().item()))
    print('  logits 极差（最大-最小，按样本）均值 = %.2f'
          % (logits.max(dim=-1).values - logits.min(dim=-1).values).mean().item())

    print('\n【4】softmax 后的 α')
    for v, label in enumerate(['结构', '元素', '序列']):
        col = alpha[:, v]
        print('  %-4s 均值=%.6f  最小=%.3e  最大=%.3e' % (
            label, col.mean().item(), col.min().item(), col.max().item()))

    print('\n【5】softmax 饱和度：max(α) 的分布')
    mx = alpha.max(dim=-1).values
    print('  max(α) 均值=%.6f   ==1.0 的样本占比=%.1f%%'
          % (mx.mean().item(), 100.0 * (mx > 0.999).float().mean().item()))

    # ---- 第一层 ReLU 之后是否"只剩一支" ----
    with torch.no_grad():
        h1 = gate[0](z_cat)
        active = (h1 > 0).float().mean(dim=0)     # 每个隐单元的激活率
    print('\n【6】门控第一层 ReLU 后的隐单元激活率')
    print('  激活率>0.5 的隐单元: %d / %d   平均激活率=%.4f'
          % (int((active > 0.5).sum()), active.numel(), active.mean().item()))
    print('  第一层权重 ‖W‖ 每一段的范数（对应 结构/元素/序列 三段输入）:')
    w0 = gate[0].weight.detach()
    d = w0.shape[1] // 3
    for i, label in enumerate(['结构', '元素', '序列']):
        print('    %-4s ‖W[:, %d:%d]‖ = %.4f' % (
            label, i * d, (i + 1) * d, w0[:, i * d:(i + 1) * d].norm(dim=1).mean().item()))


if __name__ == '__main__':
    main()
