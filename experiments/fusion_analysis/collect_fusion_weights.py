#!/usr/bin/env python
"""采集三视图动态融合权重 alpha。

在 meta-test 任务上做 test-time adaptation，逐分子记录 KRGTS 的
``TriViewFusion`` 门控权重（结构 / 元素 / 序列三视图）。

用法
----
    # 训练 1000 个 episode 后采集
    python collect_fusion_weights.py --dataset tox21 --episodes 1000 --n_support 10

    # 只采集（加载已有权重，不训练）
    python collect_fusion_weights.py --dataset tox21 --ckpt outputs/weights/tox21_10shot_seed0.pt

输出
----
    ``outputs/weights/{dataset}_{n}shot_seed{seed}.npz``
        含 ``task_ids [n_task]`` 与 ``alphas [n_task, n_mol, 3]``。
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import (                                     # noqa: E402
    DATASETS_CN, NUM_VIEWS, PROJECT_DATA_ROOT, PROJECT_ROOT, VIEW_NAMES_CN, WEIGHT_DIR,
    add_common_args, build_model_args, collect_fusion_weights,
    load_model, load_train_state, save_train_state, save_weights, set_seed,
    train_model,
)
from explight import initialize_exp, get_dump_path               # noqa: E402
from meta_learner import MetaLearner                            # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--cuda', default=1, type=int)
    args = parser.parse_args()

    # ---- 复用项目超参 ----
    dump_path = args.dump_path
    if not os.path.isabs(dump_path):
        dump_path = os.path.join(PROJECT_ROOT, dump_path)
    model_args = build_model_args({
        'dataset': args.dataset,
        'data_root': PROJECT_DATA_ROOT,      # 绝对路径，脚本可从任意目录启动
        'n_support': args.n_support,
        'n_query': args.n_query,
        'random_seed': args.seed,
        'dump_path': dump_path,
        'exp_name': 'fusion_analysis',
        'gpu': args.gpu,
        'cuda': args.cuda,
        'exp_id': 'fusion_%s_%dshot_seed%d' % (args.dataset, args.n_support, args.seed),
        # modify-gate-balance: 把 warmup 所需的真实 episode 数与门控开关透传进模型参数
        'episode': args.episodes,
        'gate_temperature': args.gate_temperature,
        'gate_entropy_w': args.gate_entropy_w,
        'gate_balance_w': args.gate_balance_w,
        'gate_view_drop': args.gate_view_drop,
        'gate_warmup_ratio': args.gate_warmup_ratio,
        'gate_alpha_floor': args.gate_alpha_floor,
    })

    device = torch.device(
        'cuda:{}'.format(model_args.gpu)
        if (torch.cuda.is_available() and model_args.cuda) else 'cpu'
    )
    set_seed(args.seed)

    logger = initialize_exp(model_args)
    logger_path = get_dump_path(model_args)
    logger.info('=' * 70)
    logger.info('三视图动态融合权重采集 | dataset=%s | %d-shot | seed=%d | device=%s',
                args.dataset, args.n_support, args.seed, device)
    logger.info('=' * 70)

    # ---- 构建元学习器（完全复用项目实现）----
    meta_learner = MetaLearner(model_args, device)

    # ---- 训练 / 加载 ----
    # 模型权重与采集数据放在同一个目录（--out_dir），这样"断点续跑"的
    # 存在性判断和实际写入路径始终一致。
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpt_path = os.path.join(
            args.out_dir, '%s_%dshot_seed%d.pkl' % (args.dataset, args.n_support, args.seed)
        )
    # 完整训练状态（模型 + 优化器 + 采样器 + 随机数状态 + episode 计数）
    state_path = os.path.join(
        args.out_dir, '%s_%dshot_seed%d.state.pkl' % (args.dataset, args.n_support, args.seed)
    )

    if args.ckpt is not None:
        # 显式指定权重 → 只采集，不训练
        logger.info('加载指定权重（只采集，不训练）：%s', args.ckpt)
        meta_learner.maml.module.load_state_dict(
            load_model(args.ckpt, map_location=device)
        )
    elif args.resume and not args.force_train and os.path.exists(state_path):
        # ---- 从中断处续跑 ----
        try:
            done = load_train_state(meta_learner, state_path, device)
        except RuntimeError as e:
            raise RuntimeError(
                '%s\n（要无视旧状态重训，请加 --force_train 1）' % e
            )
        logger.info('从训练状态续跑：已完成 %d / %d 个 episode，接着跑到 %d',
                    done, args.episodes, args.episodes)
        if done >= args.episodes:
            logger.info('训练其实已经完成（%d >= %d），直接进入采集', done, args.episodes)
        else:
            train_model(
                meta_learner, args.episodes, logger_path, logger,
                log_every=args.log_every, eval_every=args.eval_every,
                save_every=args.save_every, save_path=ckpt_path,
                start_epoch=done, state_path=state_path,
            )
        torch.save(meta_learner.maml.module.state_dict(), ckpt_path)
        logger.info('权重已保存：%s', ckpt_path)
    elif os.path.exists(ckpt_path) and not args.force_train:
        logger.info('发现已有权重，直接加载：%s', ckpt_path)
        meta_learner.maml.module.load_state_dict(
            load_model(ckpt_path, map_location=device)
        )
    else:
        if args.resume:
            logger.warning('找不到训练状态文件 %s，改为从头训练', state_path)
        logger.info('开始元训练：%d episodes', args.episodes)
        train_model(
            meta_learner, args.episodes, logger_path, logger,
            log_every=args.log_every, eval_every=args.eval_every,
            save_every=args.save_every, save_path=ckpt_path,
            start_epoch=0, state_path=state_path,
        )
        torch.save(meta_learner.maml.module.state_dict(), ckpt_path)
        logger.info('权重已保存：%s', ckpt_path)

    # ---- 采集融合权重 ----
    test_tasks = meta_learner.test_task_range
    logger.info('在 %d 个 meta-test 任务上采集融合权重：%s',
                len(test_tasks), test_tasks)
    per_task = collect_fusion_weights(
        meta_learner, test_tasks, max_molecules=args.max_molecules_per_task
    )

    # ---- 落盘 ----
    out_path = os.path.join(
        args.out_dir,
        '%s_%dshot_seed%d.npz' % (args.dataset, args.n_support, args.seed)
    )
    save_weights(
        out_path, args.dataset, args.n_support, args.seed, args.episodes, per_task
    )

    # ---- 汇总打印 ----
    all_alpha = np.concatenate([per_task[t] for t in sorted(per_task)], axis=0)

    # 没有采到任何 α：通常是 --use_seq_view 0（此时 TriViewFusion 根本不会执行，
    # 也就没有 last_view_alpha）。给出明确提示而不是让后面算出一堆 NaN。
    if all_alpha.size == 0:
        raise RuntimeError(
            '没有采集到任何融合权重。KRGTS 只有在 use_seq_view=1 时才会走 '
            'TriViewFusion 门控并写入 last_view_alpha；请确认没有传 --use_seq_view 0。'
        )

    # 自检：TriViewFusion 用 softmax 归一化，每个分子的三视图权重之和必须为 1。
    # 这一条同时验证了「读到的是门控权重而不是别的中间量」。
    sums = all_alpha.sum(axis=1)
    if not np.allclose(sums, 1.0, atol=1e-4):
        raise AssertionError(
            '采集到的融合权重之和不为 1：min=%.6f max=%.6f' % (sums.min(), sums.max())
        )
    logger.info('自检通过：每个分子的三视图权重之和 = 1（min=%.6f, max=%.6f）',
                sums.min(), sums.max())

    logger.info('-' * 70)
    logger.info('%s (%d-shot) 三视图平均融合权重：', DATASETS_CN[args.dataset], args.n_support)
    for v, name in enumerate(VIEW_NAMES_CN):
        logger.info('    %-8s  mean=%.4f  std=%.4f  min=%.4f  max=%.4f',
                    name, all_alpha[:, v].mean(), all_alpha[:, v].std(),
                    all_alpha[:, v].min(), all_alpha[:, v].max())

    # ---- 量化"动态性"的几个统计量 ----
    # H(mean_alpha)  : 平均权重分布的熵 —— 越大说明整体上某个视图越占优（偏好强）
    # mean H(alpha_i): 逐分子熵的均值 —— 越小说明单个分子上的权重越"硬"（集中在某视图）
    # 二者之差 + 逐分子熵的标准差，共同刻画"融合是按任务静态、还是按样本动态"
    def _entropy(p, axis=-1):
        p = np.clip(p, 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=axis)

    mean_alpha = all_alpha.mean(axis=0)
    mol_entropy = _entropy(all_alpha, axis=1)
    task_entropy = float(_entropy(mean_alpha))
    dominant = all_alpha.argmax(axis=1)
    dom_ratio = np.bincount(dominant, minlength=NUM_VIEWS) / len(all_alpha)

    logger.info('  动态性统计：')
    logger.info('    平均权重熵 H(mean α)        = %.4f  (最大 %.4f，越大=整体偏好越集中)',
                task_entropy, np.log(NUM_VIEWS))
    logger.info('    逐分子熵 mean / std         = %.4f / %.4f  (越小=单分子权重越硬)',
                mol_entropy.mean(), mol_entropy.std())
    logger.info('    主导视图占比                = %s',
                '  '.join('%s=%.3f' % (VIEW_NAMES_CN[v], dom_ratio[v])
                          for v in range(NUM_VIEWS)))

    logger.info('采集分子总数：%d', len(all_alpha))
    logger.info('权重已保存：%s', out_path)

    summary = {
        'dataset': args.dataset,
        'n_support': args.n_support,
        'seed': args.seed,
        'episodes': args.episodes,
        'n_molecules': int(len(all_alpha)),
        'mean_alpha': {VIEW_NAMES_CN[v]: float(all_alpha[:, v].mean())
                       for v in range(NUM_VIEWS)},
        'std_alpha': {VIEW_NAMES_CN[v]: float(all_alpha[:, v].std())
                      for v in range(NUM_VIEWS)},
        'dynamism': {
            'entropy_of_mean_alpha': task_entropy,
            'entropy_max': float(np.log(NUM_VIEWS)),
            'per_molecule_entropy_mean': float(mol_entropy.mean()),
            'per_molecule_entropy_std': float(mol_entropy.std()),
            'dominant_view_ratio': {VIEW_NAMES_CN[v]: float(dom_ratio[v])
                                    for v in range(NUM_VIEWS)},
        },
        'per_task_mean': {
            str(t): {VIEW_NAMES_CN[v]: float(per_task[t][:, v].mean())
                     for v in range(NUM_VIEWS)}
            for t in sorted(per_task) if len(per_task[t])
        },
    }
    with open(out_path.replace('.npz', '_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary['mean_alpha'], indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
