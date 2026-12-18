#!/usr/bin/env python
"""序列视图的 token 级注意力可视化（参考图 Panel B 的对应物）。

参考图里的 Panel B 展示的是"模型在看哪里"（3D 结合位点 + 注意力热图）。
在分子性质预测里，等价的可视化是：**序列视图到底在 SMILES 的哪些 token 上用力**。

做法（全部在实验目录内完成，**不修改模型代码**）：
1. 运行时给 ``models.model.StableTransformerBlock.forward`` 打一个等价补丁，
   把 ``nn.MultiheadAttention`` 返回的注意力矩阵留下来（原实现丢弃了它）。
   补丁的数学与原实现逐行一致，只是多存了一个变量，所以数值不受影响。
2. 复用 ``MetaLearner`` 走**真实的推理路径**（同样的相似度矩阵、同样的
   任务节点），跑一次 query 前向。
3. 计算每个 token **被接收到的注意力**（在有效 query 位置上取均值）。
4. 把每个分子画成一条 SMILES token 色带，颜色深浅 = 该 token 的注意力权重，
   并标出该分子的序列视图融合权重 α_seq。

用法
----
    python plot_token_attention.py --ckpt outputs/weights/tox21_10shot_seed0.pkl
"""

import argparse
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
from matplotlib.patches import Rectangle               # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import build_model_args, PROJECT_DATA_ROOT   # noqa: E402
from dataset import dataset_sampler                            # noqa: E402
from dataset.dataset import SMILES_VOCAB                       # noqa: E402
from meta_learner import MetaLearner                           # noqa: E402
from models.model import KRGTS, StableTransformerBlock        # noqa: E402

# 与 plot_fusion_weights.py 保持一致的色板
SERIES_COLORS = ['#257de0', '#f47230', '#00b894']
SEQUENTIAL_BLUE = [
    '#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1',
    '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be',
    '#1757ac', '#0f4a96', '#0e3d7e',
]
INK_PRIMARY = '#191919'
INK_SECONDARY = '#666666'
SURFACE = '#ffffff'

ID2TOKEN = {v: k for k, v in SMILES_VOCAB.items()}

LANG = {
    'zh': {
        'title': '序列视图的 token 级注意力（结构表示之外的另一条信息通路）',
        'sub': '色带深浅 = 该 SMILES token 被接收到的注意力；'
               'α_seq = 该分子在本次前向中的序列视图融合权重',
    },
    'en': {
        'title': 'Token-level attention of the sequence view',
        'sub': 'Color depth = attention received by each SMILES token; '
               'α_seq = sequence-view fusion weight of that molecule',
    },
}


# =====================================================================
# 运行时补丁：保留注意力矩阵
# =====================================================================
def patch_blocks_to_capture_attention():
    """给 StableTransformerBlock 打补丁，额外保存注意力矩阵。

    补丁与原实现的计算完全一致（同样的 self.attn / norm / ffn 调用顺序）。
    原实现本来就用 ``need_weights=True``，所以打补丁不会改变任何数值。
    """
    def patched_forward(self, x, key_padding_mask=None):
        attn_out, attn_w = self.attn(
            x, x, x, key_padding_mask=key_padding_mask, need_weights=True
        )
        self.last_attn = attn_w.detach()      # [B, L, L]
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x

    StableTransformerBlock.forward = patched_forward


# =====================================================================
# 采集
# =====================================================================
def collect_token_attention(meta_learner, task_id, n_show=6, n_support=10,
                            n_query=64):
    """在某个 meta-test 任务上跑一次 query 前向，取出 token 级注意力。

    返回 list of dict：
        ``{'smiles', 'tokens', 'attn', 'alpha'}``
    其中 ``attn[j]`` 是第 j 个 token 被接收到的注意力，
    ``alpha`` 是该分子的三视图融合权重（可能是 None）。
    """
    from torch_geometric.data import Batch

    device = meta_learner.device
    args = meta_learner.args

    s_data, q_data, s_id, _ = dataset_sampler(
        meta_learner.dataset, n_support, n_query, tgt_id=int(task_id), inductive=True
    )
    s_id = torch.LongTensor(s_id).to(device)
    s_data = Batch.from_data_list(s_data).to(device)

    keep = list(range(min(n_show, len(q_data))))
    q_batch = Batch.from_data_list([q_data[i] for i in keep]).to(device)

    sca_adj, gro_adj = meta_learner.compute_similarity_chunk(
        s_id, q_batch.id, args.rel_top_k
    )
    sca_adj = sca_adj.to(device)
    gro_adj = gro_adj.to(device)

    model = meta_learner.maml.module
    model.eval()
    with torch.no_grad():
        model(s_data, q_batch, sca_adj, gro_adj,
              torch.tensor([[int(task_id)]], device=device))

    # 取最后一层 Transformer 的注意力（更贴近输出）
    attn = model.seq_encoder.layers[-1].last_attn        # [B, L, L]
    n_rows = q_batch.seq_input_ids.size(0)
    ids_all = q_batch.seq_input_ids.view(n_rows, -1)
    mask = q_batch.seq_attention_mask.view(n_rows, -1).float()

    # 每个 token 被接收到的注意力（有效 query 位置上的均值）
    w = attn * mask.unsqueeze(1)
    received = w.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    alpha = getattr(model, 'last_view_alpha', None)
    alpha = alpha.detach().cpu().numpy() if alpha is not None else None

    out = []
    for i in range(len(keep)):
        n_tok = int(mask[i].sum().item())
        tokens = [ID2TOKEN.get(int(t), '?') for t in ids_all[i][:n_tok]]
        out.append({
            'smiles': q_data[keep[i]].smiles,
            'tokens': tokens,
            'attn': received[i, :n_tok].cpu().numpy(),
            'alpha': alpha[i] if alpha is not None and i < len(alpha) else None,
        })
    return out


# =====================================================================
# 绘制
# =====================================================================
def draw_row(ax, rec, row_idx):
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
        ax.text(j + 0.5, 0.5, tok, ha='center', va='center', fontsize=6.4,
                color='#ffffff' if w > 0.55 else INK_PRIMARY)

    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.axis('off')
    smi = rec['smiles']
    label = 'M%-2d ' % (row_idx + 1)
    if rec['alpha'] is not None:
        label += 'α_seq=%.2f  ' % rec['alpha'][2]
    ax.set_title(label + (smi[:60] + '…' if len(smi) > 60 else smi),
                 color=INK_PRIMARY, fontsize=7.4, loc='left', pad=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True, type=str, help='模型权重路径')
    parser.add_argument('--dataset', default='tox21', choices=['tox21', 'sider', 'muv'])
    parser.add_argument('--task', default=None, type=int, help='测试任务 id（默认第一个）')
    parser.add_argument('--n_show', default=6, type=int, help='展示几个分子')
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--n_query', default=64, type=int)
    parser.add_argument('--out', default='outputs/figures/token_attention.png')
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    parser.add_argument('--lang', default='zh', choices=['zh', 'en'])
    args = parser.parse_args()

    # 字体
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ['Noto Sans CJK JP', 'Droid Sans Fallback', 'Source Han Sans SC']:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            break

    model_args = build_model_args({
        'dataset': args.dataset, 'data_root': PROJECT_DATA_ROOT,
        'n_support': args.n_support, 'n_query': args.n_query,
        'cuda': args.cuda, 'gpu': args.gpu,
    })
    device = torch.device('cuda:{}'.format(args.gpu)
                          if (torch.cuda.is_available() and args.cuda) else 'cpu')

    patch_blocks_to_capture_attention()

    # 复用 MetaLearner：拿到真实的相似度矩阵与数据集
    meta_learner = MetaLearner(model_args, device)
    model = meta_learner.maml.module
    model.load_state_dict(torch.load(args.ckpt, map_location=device), strict=True)

    test_range = meta_learner.test_task_range
    task_id = args.task if args.task is not None else int(test_range[0])

    recs = collect_token_attention(
        meta_learner, task_id, n_show=args.n_show,
        n_support=args.n_support, n_query=args.n_query,
    )

    L = LANG[args.lang]
    n = len(recs)
    # 让 token 格子接近正方形：图宽随最长分子长度走，而不是拉满 15.5 英寸
    max_n = max((len(r['tokens']) for r in recs), default=1)
    cell_w = 0.30                       # 每个 token 格的宽度（英寸）
    fig_w = min(16.0, cell_w * max_n + 0.8)
    row_h = cell_w + 0.42              # 格子 + 上方一行标题
    fig_h = row_h * n + 1.5

    fig, axes = plt.subplots(n, 1, figsize=(fig_w, fig_h), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for i, rec in enumerate(recs):
        draw_row(axes[i], rec, i)

    # 标题/副标题用英寸换算成 figure 坐标，避免不同图高下互相压字
    title_h = 0.26 / fig_h
    fig.text(0.02, 0.99, L['title'], color=INK_PRIMARY, fontsize=12.5,
             fontweight='semibold', ha='left', va='top')
    fig.text(0.02, 0.99 - title_h, L['sub'], color=INK_SECONDARY, fontsize=8.5,
             ha='left', va='top')
    fig.text(0.02, 0.01,
             'KRGTS · dataset=%s · meta-test task=%d' % (args.dataset, task_id),
             color=INK_SECONDARY, fontsize=8, ha='left', va='bottom')

    fig.tight_layout(rect=[0, 0.30 / fig_h, 1, 1 - 0.85 / fig_h])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    fig.savefig(os.path.splitext(args.out)[0] + '.pdf', facecolor=SURFACE)
    print('图片已保存：%s (+ .pdf)' % args.out)


if __name__ == '__main__':
    main()
