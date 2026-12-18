#!/usr/bin/env python
"""训练状态存取 / 续跑的单元测试（不占用 GPU，可随时跑）。

验证 ``fusion_common.save_train_state`` / ``load_train_state`` 往返无损：
模型权重、meta 优化器状态、两个采样器的策略梯度优化器状态、
MovingAVG 计数、以及**随机数状态**都要能原样恢复。

最关键的一条是随机数状态：只有它也被恢复，"续跑"才和"不中断地跑完"
完全等价（同样的 episode 序列、同样的任务采样、同样的辅助任务采样）。

用法
----
    python test_resume.py
"""

import os
import random
import sys
import types
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fusion_common import load_train_state, save_train_state   # noqa: E402
from meta_learner import MovingAVG                             # noqa: E402

TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'outputs', '_test_state.pkl')


def make_stub(args=None):
    """造一个与 MetaLearner 同构的最小对象（只保留需要的状态）。"""
    stub = types.SimpleNamespace()
    stub.maml = types.SimpleNamespace(module=nn.Linear(6, 4))
    stub.opt = optim.AdamW(stub.maml.module.parameters(), lr=0.001)
    stub.task_selector = nn.Linear(4, 3)
    stub.task_opt = optim.AdamW(stub.task_selector.parameters(), lr=0.001)
    stub.auxiliary_selector = nn.Linear(4, 3)
    stub.auxiliary_opt = optim.AdamW(stub.auxiliary_selector.parameters(), lr=0.001)
    stub.task_reward_avg = MovingAVG()
    stub.args = args if args is not None else argparse.Namespace(
        dataset='tox21', n_support=10, seed=0, view_align_w=0.01,
        second_order=1, command='python collect_fusion_weights.py ...',
    )
    return stub


def draw():
    """取一组随机数，用来比较"中断后"与"不中断"的随机序列。"""
    return (random.random(),
            float(np.random.rand()),
            float(torch.rand(1).item()))


def check(name, ok, detail=''):
    print('  %-46s %s%s' % (name, 'PASS' if ok else '**FAIL**',
                            ('  ' + detail) if detail else ''))
    return ok


def main():
    ok = True

    # ---------- 造状态并存盘 ----------
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)

    stub = make_stub()
    # 让优化器真正动过一次，这样 state_dict 里有非平凡的动量/方差
    x = torch.randn(4, 6)
    stub.opt.zero_grad()
    stub.maml.module(x).sum().backward()
    stub.opt.step()
    for _ in range(3):
        stub.task_reward_avg.update(float(np.random.rand()))

    # ---- 在"破坏"之前把原值抄下来，作为比对基准 ----
    orig_weight = stub.maml.module.weight.detach().clone()
    orig_opt = {k: {kk: (v[kk].clone() if torch.is_tensor(v[kk]) else v[kk])
                    for kk in v}
                for k, v in stub.opt.state_dict()['state'].items()}
    orig_ts = [p.detach().clone() for p in stub.task_selector.parameters()]
    orig_as = [p.detach().clone() for p in stub.auxiliary_selector.parameters()]
    orig_avg = (stub.task_reward_avg.count, stub.task_reward_avg.avg)

    draw()                      # 消耗一点随机数

    os.makedirs(os.path.dirname(TMP), exist_ok=True)
    save_train_state(stub, 42, TMP)
    print('已写出状态文件：%s（%.1f KB）' % (TMP, os.path.getsize(TMP) / 1024))

    # 存盘点之后的下一个随机数 —— 续跑后应该接着拿到它
    expected_next = draw()

    # ---------- 破坏状态，模拟"训练被中断" ----------
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    with torch.no_grad():
        stub.maml.module.weight.fill_(0.0)
    stub.task_reward_avg.count = 0
    stub.task_reward_avg.avg = 0.0
    stub.opt.zero_grad()
    stub.maml.module(x).sum().backward()
    stub.opt.step()             # 动量被污染
    draw()                      # 随机流被推走

    # ---------- 读回 ----------
    stub2 = make_stub()
    epoch = load_train_state(stub2, TMP, torch.device('cpu'))

    print('\n校验：')
    ok &= check('episode 计数恢复', epoch == 42, 'got=%d' % epoch)

    same_model = torch.allclose(orig_weight, stub2.maml.module.weight)
    ok &= check('模型权重恢复', same_model)

    # 优化器状态：AdamW 的 exp_avg / exp_avg_sq / step
    s2 = stub2.opt.state_dict()['state']
    same_opt = all(
        torch.allclose(orig_opt[k][kk], s2[k][kk])
        for k in orig_opt for kk in ('exp_avg', 'exp_avg_sq')
    ) and all(orig_opt[k]['step'] == s2[k]['step'] for k in orig_opt)
    ok &= check('meta 优化器状态恢复（exp_avg / exp_avg_sq / step）', same_opt)

    same_ts = all(torch.allclose(a, b) for a, b in
                  zip(orig_ts, stub2.task_selector.parameters()))
    ok &= check('任务选择器权重恢复', same_ts)

    same_as = all(torch.allclose(a, b) for a, b in
                  zip(orig_as, stub2.auxiliary_selector.parameters()))
    ok &= check('辅助任务选择器权重恢复', same_as)

    ok &= check('MovingAVG 计数/均值恢复',
                (stub2.task_reward_avg.count, stub2.task_reward_avg.avg) == orig_avg,
                'count=%d avg=%.6f' % (stub2.task_reward_avg.count,
                                       stub2.task_reward_avg.avg))

    # ---------- 关键：随机数状态 ----------
    actual_next = draw()
    same_rng = all(abs(a - b) < 1e-12 for a, b in zip(expected_next, actual_next))
    ok &= check('随机数状态恢复（python / numpy / torch）', same_rng,
                'expected=%s actual=%s' % (expected_next, actual_next))

    # ---------- 超参一致性检查 ----------
    # 1) 只改了 command（续跑时命令行必然不同）→ 不应报错
    stub3 = make_stub(argparse.Namespace(
        dataset='tox21', n_support=10, seed=0, view_align_w=0.01,
        second_order=1, command='python collect_fusion_weights.py --resume 1 ...',
    ))
    try:
        load_train_state(stub3, TMP, torch.device('cpu'))
        ok &= check('仅命令行不同 → 允许续跑', True)
    except RuntimeError as e:
        ok &= check('仅命令行不同 → 允许续跑', False, str(e)[:90])

    # 2) 改了实质超参 → 必须报错
    stub4 = make_stub(argparse.Namespace(
        dataset='tox21', n_support=10, seed=0, view_align_w=0.5,   # 改了
        second_order=1, command='python collect_fusion_weights.py --resume 1 ...',
    ))
    try:
        load_train_state(stub4, TMP, torch.device('cpu'))
        ok &= check('实质超参不同 → 拒绝续跑', False, '竟然没报错')
    except RuntimeError:
        ok &= check('实质超参不同 → 拒绝续跑', True)

    # ---------- 清理 ----------
    if os.path.exists(TMP):
        os.remove(TMP)

    print('\n%s' % ('全部通过 ✓' if ok else '存在失败项 ✗'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
