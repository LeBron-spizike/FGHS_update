#!/usr/bin/env python
"""**单视图消融**：把门控强制成 one-hot，看每个视图单独能拿多少 meta-test AUROC。

要回答的问题
------------
门控坍塌到某个视图，到底是"那个视图确实最有信息量"，
还是"优化过程中谁先跑赢就锁死谁"？本脚本给出直接证据：

* 对同一个 checkpoint，分别强制 α = e_结构 / e_元素 / e_序列，以及不强制（native）；
* 每个配置下跑一遍完整的 meta-test 评测（``MetaLearner.test_step``，同样的
  MAML test-time adaptation、辅助任务采样、ROC-AUC 计算）；
* 四个配置**共用同一组随机种子**（任务采样、support/query 采样、dropout）
  ⇒ 是配对比较，差异只来自"用了哪个视图"。

如果"坍塌赢家视图的单视图 AUROC 显著最高" ⇒ 门控确实在做事，只是**过度自信**；
如果各视图 AUROC 接近 ⇒ 坍塌纯粹是优化动态的产物，视图本身没有优劣。

与仓库默认协议的**唯一差别**
---------------------------
仓库默认 query 集是按原始比例抽 16 个分子。对 MUV（正样本率 0.2%，
每个 task 只有 ~29 个正样本），16 个 query 里几乎必然没有正样本 ⇒
``roc_auc_score`` 直接抛 "Only one class present"。

因此本脚本默认用**类别平衡的 query 集**（正负各抽 n_query 个），
让 AUC 在三个数据集上都可计算且方差更小。``--balance_query 0`` 可退回仓库默认协议。

用法
----
    python eval_per_view.py --ckpt outputs/weights/muv_10shot_seed0.pkl \
        --dataset muv --n_support 10 --n_query 16

    # 早期 checkpoint（动态融合还没坍塌时）对比
    python eval_per_view.py --ckpt outputs/ckpt_snapshots/muv_10shot_ep200.pkl \
        --dataset muv --n_support 10
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import PROJECT_ROOT  # noqa: E402
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import models.model as model_module                      # noqa: E402
from dataset.sampler import dataset_sampler as _orig_sampler  # noqa: E402
from explight import get_dump_path, initialize_exp, set_seed  # noqa: E402
from fusion_common import (DATASETS_CN, PROJECT_DATA_ROOT, build_model_args,  # noqa: E402
                           load_model)
from meta_learner import MetaLearner                     # noqa: E402

VIEW_IDX = {'struct': 0, 'element': 1, 'seq': 2}
VIEW_CN = {'struct': '结构视图', 'element': '元素视图', 'seq': '序列视图'}

# --------------------------------------------------------------- 门控强制 --
FORCE_VIEW = None          # None / 'struct' / 'element' / 'seq'
_ORIG_FWD = model_module.TriViewFusion.forward


def _patched_forward(self, z_struct, z_element, z_seq):
    if FORCE_VIEW is None:
        return _ORIG_FWD(self, z_struct, z_element, z_seq)
    z_cat = torch.cat([z_struct, z_element, z_seq], dim=-1)
    alpha = torch.zeros(z_struct.size(0), 3, device=z_struct.device, dtype=z_struct.dtype)
    alpha[:, VIEW_IDX[FORCE_VIEW]] = 1.0
    z = (alpha[:, 0:1] * z_struct +
         alpha[:, 1:2] * z_element +
         alpha[:, 2:3] * z_seq)
    z = self.out(z)
    return z, alpha


model_module.TriViewFusion.forward = _patched_forward


# ------------------------------------------------------ 类别平衡的采样器 --
BALANCE_QUERY = True
K_POS = 4           # query 里固定抽多少个正样本（全数据集取最小可用量，保证各任务等长）
K_NEG = 16          # query 里固定抽多少个负样本


def _balanced_sampler(dataset, n_support, n_query, tgt_id, inductive=False, sample=False):
    """support 逻辑与仓库完全一致；query 改为**正负各固定数量**。

    两个必要改动：

    1. **类别平衡** —— 仓库默认按原始比例抽 query。对 MUV（正样本率 0.2%，
       每个 task 只有 ~29 个正样本），16 个随机 query 里几乎必然全是负样本，
       ``roc_auc_score`` 会直接抛 "Only one class present"。
    2. **等长** —— ``MetaLearner.sample_data`` 用 ``torch.LongTensor(list_of_lists)``
       把各任务的 query id 列表堆成张量，要求**每个任务长度完全相同**。
       不同 task 的正样本可用量不同（MUV 24~30 个），若按各自可用量抽样，
       长度就会不等而报错。所以正/负样本数取**全数据集的最小可用量**，
       保证每个任务抽出来的 query 一样长。
    """
    tgt_index_list = dataset.index_list[tgt_id]
    class0_num, class1_num = len(tgt_index_list[0]), len(tgt_index_list[1])
    if class0_num > n_support and class1_num > n_support:
        support_i_0 = random.sample(tgt_index_list[0], n_support)
        support_i_1 = random.sample(tgt_index_list[1], n_support)
    elif class0_num <= n_support < class1_num:
        support_i_0 = random.sample(tgt_index_list[0], class0_num - 1)
        support_i_1 = random.sample(tgt_index_list[1], 2 * n_support - class0_num + 1)
    else:
        support_i_0 = random.sample(tgt_index_list[0], 2 * n_support - class1_num + 1)
        support_i_1 = random.sample(tgt_index_list[1], class1_num - 1)
    support_list = support_i_0 + support_i_1

    if not BALANCE_QUERY:
        return _orig_sampler(dataset, n_support, n_query, tgt_id, inductive, sample)

    q0 = [i for i in tgt_index_list[0] if i not in support_list]
    q1 = [i for i in tgt_index_list[1] if i not in support_list]
    kp = max(1, min(K_POS, len(q1)))
    kn = max(1, min(K_NEG, len(q0)))
    query_list = random.sample(q1, kp) + random.sample(q0, kn)
    return dataset[support_list], dataset[query_list], support_list, query_list


def _compute_query_sizes(dataset, n_support):
    """算出全数据集里"每个任务都够用"的正/负 query 数量。"""
    avail1, avail0 = [], []
    for tgt_index_list in dataset.index_list:
        c0, c1 = len(tgt_index_list[0]), len(tgt_index_list[1])
        used1 = n_support if c1 > n_support else max(c1 - 1, 0)
        used0 = n_support if c0 > n_support else max(c0 - 1, 0)
        avail1.append(c1 - used1)
        avail0.append(c0 - used0)
    return (min(avail1) if avail1 else 0), (min(avail0) if avail0 else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', required=True, type=str)
    parser.add_argument('--dataset', default='tox21', choices=list(DATASETS_CN))
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--n_query', default=16, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--balance_query', default=1, type=int)
    parser.add_argument('--out', default=None, type=str)
    args = parser.parse_args()

    global BALANCE_QUERY
    BALANCE_QUERY = bool(args.balance_query)

    model_args = build_model_args({        'dataset': args.dataset, 'data_root': PROJECT_DATA_ROOT,
        'n_support': args.n_support, 'n_query': args.n_query,
        'cuda': args.cuda, 'gpu': args.gpu, 'random_seed': args.seed,
    })
    device = torch.device('cuda:{}'.format(args.gpu)
                          if (torch.cuda.is_available() and args.cuda) else 'cpu')

    set_seed(args.seed)
    logger = initialize_exp(model_args)
    logger_path = get_dump_path(model_args)

    meta_learner = MetaLearner(model_args, device)
    model = meta_learner.maml.module
    model.load_state_dict(load_model(args.ckpt, map_location=device), strict=True)
    model.eval()

    # 采样器换成平衡版（只在 meta_learner 的命名空间里换，不动 dataset 包）
    import meta_learner as ml_mod
    ml_mod.dataset_sampler = _balanced_sampler

    global K_POS, K_NEG
    if BALANCE_QUERY:
        a1, a0 = _compute_query_sizes(meta_learner.dataset, args.n_support)
        K_POS = max(1, min(args.n_query, a1))
        K_NEG = max(1, min(args.n_query, a0))
        print('平衡 query：每个任务 %d 个正样本 + %d 个负样本（全数据集最小可用量）'
              % (K_POS, K_NEG))

    results = {}
    modes = ['native', 'struct', 'element', 'seq']
    for mode in modes:
        # 每个模式前重置种子 ⇒ 四个模式看到完全相同的任务/样本（配对比较）
        set_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        ml_mod.dataset_sampler = _balanced_sampler

        FORCE_VIEW = None if mode == 'native' else mode
        globals()['FORCE_VIEW'] = FORCE_VIEW

        try:
            auc = meta_learner.test_step(logger_path)
        except Exception as exc:            # noqa: BLE001
            auc = float('nan')
            logger.warning('模式 %s 评测失败：%s', mode, exc)
        results[mode] = auc
        logger.info('单视图消融 %-8s  meta-test AUROC = %s', mode, auc)

    print('\n' + '=' * 72)
    print('单视图消融  |  ckpt=%s  dataset=%s  %d-shot  query=%s'
          % (os.path.basename(args.ckpt), args.dataset, args.n_support,
             '平衡' if BALANCE_QUERY else '仓库默认'))
    print('=' * 72)
    for mode in modes:
        label = 'native（门控自己决定）' if mode == 'native' else VIEW_CN[mode] + ' 单独用'
        print('  %-24s AUROC = %.4f' % (label, results[mode]))
    print('-' * 72)
    best = max((m for m in modes if m != 'native'),
               key=lambda m: (results[m] if results[m] == results[m] else -1))
    print('  单视图里最好的：%s' % VIEW_CN[best])

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump({'ckpt': args.ckpt, 'dataset': args.dataset,
                       'n_support': args.n_support, 'n_query': args.n_query,
                       'balanced_query': BALANCE_QUERY, 'auc': results},
                      f, indent=2, ensure_ascii=False)
        print('  已写出：%s' % args.out)


if __name__ == '__main__':
    main()
