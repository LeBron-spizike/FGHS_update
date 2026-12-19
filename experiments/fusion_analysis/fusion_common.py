"""三视图动态融合权重（alpha）采集的共用工具。

设计约束
--------
* **不修改 KRGTS 项目的任何模型代码**：本模块只 ``import`` 项目中的
  ``models`` / ``dataset`` / ``meta_learner`` / ``args_parser``，
  所有被复用的类保持原样。
* 融合权重 alpha 由 ``KRGTS.encode_mol`` 在前向过程中写入
  ``self.last_view_alpha``（形状 ``[B, 3]``，逐分子一组权重，
  依次对应 结构 / 元素 / 序列 三个视图）。
  本模块只负责 **读取** 它，不触碰它的写入逻辑。
* 超参复用项目的 ``args_parser``：通过临时替换 ``sys.argv`` 把实验级
  覆盖项注入项目解析器，这样默认值永远与项目保持一致，不会漂移。

视图顺序（与 ``models/model.py`` 的 ``TriViewFusion.forward`` 一致）
    0 = 结构视图 structure  (GIN 细粒度原子-键图)
    1 = 元素视图 element    (原子-元素-官能团层级语义图)
    2 = 序列视图 sequence   (SMILES Transformer)
"""

import os
import sys
import random
import argparse

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

# ---------------------------------------------------------------- 路径 --
# experiments/fusion_analysis/fusion_common.py -> 项目根目录
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from args_parser import args_parser          # noqa: E402  (复用项目超参)
from meta_learner import MetaLearner          # noqa: E402  (复用元学习逻辑)
from dataset import dataset_sampler           # noqa: E402  (复用少样本采样)
from explight import set_seed, load_model                # noqa: E402

# ------------------------------------------------------------ 视图常量 --
VIEW_NAMES = ('structure', 'element', 'sequence')
VIEW_NAMES_CN = ('结构视图', '元素视图', '序列视图')
NUM_VIEWS = len(VIEW_NAMES)

DATASETS = ('tox21', 'sider', 'muv')
DATASETS_CN = {'tox21': 'Tox21', 'sider': 'SIDER', 'muv': 'MUV'}

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT_DIR = os.path.join(HERE, 'outputs', 'weights')
FIGURE_DIR = os.path.join(HERE, 'outputs', 'figures')
PROJECT_DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')


# ------------------------------------------------------------ 参数构建 --
def build_model_args(overrides=None):
    """复用项目的 ``args_parser`` 构造模型超参命名空间。

    做法：把实验级覆盖项拼成 argv，临时替换 ``sys.argv`` 后调用项目解析器。
    好处：项目 ``args_parser`` 里所有默认值与后处理逻辑（例如
    ``rel_nan_w != 0`` 时把 ``num_relation_attr`` 置 4、
    ``rel_top_k`` 缺省为 ``n_support - 1``）都被自动继承，不会与主仓漂移。
    """
    argv = ['args_parser']
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if isinstance(value, bool):
            value = int(value)
        argv += ['--' + key, str(value)]
    old_argv = sys.argv
    sys.argv = argv
    try:
        return args_parser()
    finally:
        sys.argv = old_argv


def add_common_args(parser: argparse.ArgumentParser):
    """实验脚本共用的命令行参数。"""
    parser.add_argument('--dataset', default='tox21', choices=list(DATASETS),
                        help='目标数据集')
    parser.add_argument('--episodes', default=1000, type=int,
                        help='元训练 episode 数（0 表示只采集不训练）')
    parser.add_argument('--n_support', default=10, type=int, help='support 集大小')
    parser.add_argument('--n_query', default=16, type=int, help='query 集大小')
    parser.add_argument('--seed', default=0, type=int, help='随机种子')
    parser.add_argument('--log_every', default=100, type=int, help='训练日志间隔')
    parser.add_argument('--eval_every', default=0, type=int,
                        help='训练过程中的 ROC-AUC 评测间隔（0 = 不评测）')
    parser.add_argument('--save_every', default=200, type=int,
                        help='中间权重保存间隔（0 = 只在训练结束时保存）')
    parser.add_argument('--max_molecules_per_task', default=256, type=int,
                        help='每个测试任务最多采集多少个 query 分子的融合权重')
    parser.add_argument('--ckpt', default=None, type=str,
                        help='已训练模型权重路径（提供则跳过训练）')
    parser.add_argument('--resume', default=0, type=int,
                        help='从上次中断处继续训练：读取 <权重名>.state.pkl 里保存的'
                             '完整训练状态（模型 + meta 优化器 + 采样器优化器 + '
                             '随机数状态 + 已完成 episode 数），接着跑完剩余 episode')
    parser.add_argument('--force_train', default=0, type=int,
                        help='即使已有同名权重也强制重新训练')
    parser.add_argument('--out_dir', default=WEIGHT_DIR, type=str,
                        help='权重 .npz 输出目录')
    parser.add_argument('--dump_path', default='Log/', type=str,
                        help='训练日志目录')
    # modify-gate-balance
    parser.add_argument('--gate_temperature', default=1.0, type=float)
    parser.add_argument('--gate_entropy_w', default=0.0, type=float)
    parser.add_argument('--gate_balance_w', default=0.0, type=float)
    parser.add_argument('--gate_view_drop', default=0.0, type=float)
    parser.add_argument('--gate_warmup_ratio', default=0.0, type=float)
    parser.add_argument('--gate_alpha_floor', default=0.0, type=float)
    return parser


# ---------------------------------------------------- 训练状态存取 --
# 只存模型权重是不够的：元训练里还有 meta 优化器（AdamW）、任务选择器与
# 辅助任务选择器的策略梯度优化器、以及随机数状态。缺任何一个，"续跑"都会
# 退化成"重新训练"。下面这组函数负责把整套状态原子地存下来 / 读回去。
def _args_snapshot(args):
    """把模型超参取成可比较、可 JSON 化的 dict。

    排除几个**非语义**字段：
    * ``command`` —— ``explight.initialize_exp`` 会把整条命令行塞进来，
      续跑时的命令行必然不同（多了 ``--resume 1``），比它没有意义；
    * ``exp_id`` / ``exp_name`` —— 由 dataset/shot/seed 派生，
      而这三个字段本身已经在比对列表里。
    """
    volatile = {'command', 'exp_id', 'exp_name'}
    out = {}
    for k, v in sorted(vars(args).items()):
        if k in volatile:
            continue
        if isinstance(v, (int, float, str, bool, type(None))):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def save_train_state(meta_learner, epoch, path):
    """保存**完整**训练状态，使训练可以从中断处精确续跑。"""
    state = {
        'epoch': int(epoch),
        'config': _args_snapshot(meta_learner.args),
        'model': meta_learner.maml.module.state_dict(),
        'opt': meta_learner.opt.state_dict(),
        'task_selector': meta_learner.task_selector.state_dict(),
        'task_opt': meta_learner.task_opt.state_dict(),
        'auxiliary_selector': meta_learner.auxiliary_selector.state_dict(),
        'auxiliary_opt': meta_learner.auxiliary_opt.state_dict(),
        'task_reward_avg': (meta_learner.task_reward_avg.count,
                            meta_learner.task_reward_avg.avg),
        'rng': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)        # 原子替换：中途被杀不会留下半个文件
    return state


def load_train_state(meta_learner, path, device, strict_config=True):
    """读回完整训练状态，返回**已完成**的 episode 数。

    ``strict_config=True`` 时会先比对保存下来的超参与当前超参；
    只要有一个不一致就抛错 —— 否则会在"换了超参"的情况下静默续跑，
    把两套不同配置的训练混进同一个模型里。
    """
    state = torch.load(path, map_location=device, weights_only=False)

    # ---- 超参一致性检查（必须先于任何状态写入）----
    saved_cfg = state.get('config')
    if strict_config and saved_cfg:
        cur_cfg = _args_snapshot(meta_learner.args)
        diff = []
        for k in sorted(set(saved_cfg) | set(cur_cfg)):
            if saved_cfg.get(k) != cur_cfg.get(k):
                diff.append('%s: 存档=%r 当前=%r'
                            % (k, saved_cfg.get(k), cur_cfg.get(k)))
        if diff:
            raise RuntimeError(
                '训练状态 %s 的超参与当前不一致，不能续跑：\n  %s\n'
                '（确实要换配置重训，请加 --force_train 或删掉该 .state.pkl）'
                % (path, '\n  '.join(diff))
            )

    meta_learner.maml.module.load_state_dict(state['model'])
    meta_learner.opt.load_state_dict(state['opt'])
    meta_learner.task_selector.load_state_dict(state['task_selector'])
    meta_learner.task_opt.load_state_dict(state['task_opt'])
    meta_learner.auxiliary_selector.load_state_dict(state['auxiliary_selector'])
    meta_learner.auxiliary_opt.load_state_dict(state['auxiliary_opt'])
    (meta_learner.task_reward_avg.count,
     meta_learner.task_reward_avg.avg) = state['task_reward_avg']

    # 随机数状态：保证续跑后的 episode 序列与不中断时一致
    rng = state.get('rng')
    if rng:
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if rng.get('cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])

    return int(state.get('epoch', 0))


# ------------------------------------------------------------ 训练循环 --
def train_model(meta_learner, episodes, logger_path, logger,
                log_every=100, eval_every=0, save_every=0, save_path=None,
                start_epoch=0, state_path=None):
    """复用 ``MetaLearner.train_step`` 做元训练。

    ``save_every > 0`` 时每 ``save_every`` 个 episode 存一次中间权重，
    这样即使训练被提前打断，也有一份可用的模型用于采集融合权重。

    ``state_path`` 不为空时，额外保存**完整训练状态**（模型 + meta 优化器 +
    两个采样器的策略梯度优化器 + 随机数状态 + 已完成 episode 数），
    配合 ``--resume`` 可以从中断处精确续跑。

    ``start_epoch`` > 0 时从该 episode 之后继续（配合 ``load_train_state``）。
    """
    for epoch in range(start_epoch + 1, episodes + 1):
        loss_cls, reward, auxi_return = meta_learner.train_step(epoch, logger_path)
        if epoch == 1 or epoch % log_every == 0:
            logger.info(
                'episode %d | loss=%.4f meta_reward=%.4f auxi_reward=%.4f'
                % (epoch, loss_cls, reward, auxi_return)
            )
        if eval_every and epoch % eval_every == 0:
            score = meta_learner.test_step(logger_path)
            logger.info('episode %d | eval ROC-AUC = %.5f' % (epoch, score))
        if save_every and save_path and epoch % save_every == 0 and epoch < episodes:
            tmp = save_path + '.tmp'
            torch.save(meta_learner.maml.module.state_dict(), tmp)
            os.replace(tmp, save_path)
            logger.info('episode %d | 中间权重已保存：%s' % (epoch, save_path))
        if state_path and save_every and epoch % save_every == 0:
            save_train_state(meta_learner, epoch, state_path)
            logger.info('episode %d | 训练状态已保存：%s（中断后可用 --resume 续跑）'
                        % (epoch, state_path))

    # 训练正常结束：再存一次最终状态（episode == episodes）
    if state_path:
        save_train_state(meta_learner, episodes, state_path)


# ------------------------------------------------- 融合权重 alpha 采集 --
def collect_fusion_weights(meta_learner, tasks, max_molecules=256):
    """在给定任务上做 test-time adaptation，收集 **逐分子** 的融合权重。

    流程与 ``MetaLearner.test_step`` 保持一致（同样的辅助任务采样、同样的
    内循环适配、同样的 query 前向），唯一区别是不计算 ROC-AUC，而是把
    ``KRGTS.encode_mol`` 写下的 ``last_view_alpha`` 取出来。

    返回
    ----
    dict[int, np.ndarray]
        ``task_id -> [n_molecules, 3]``，三列依次为
        结构 / 元素 / 序列 视图的融合权重，每行一个分子，且三列之和为 1。
    """
    device = meta_learner.device
    args = meta_learner.args
    n_support = meta_learner.n_support
    n_query = meta_learner.n_query

    model = meta_learner.maml.clone()
    model.train()

    per_task = {}
    for task_i in tasks:
        s_data, q_data, s_data_id, _ = dataset_sampler(
            meta_learner.dataset, n_support, n_query,
            tgt_id=int(task_i), inductive=True
        )
        s_data_id = torch.LongTensor(s_data_id).to(device)
        s_data = Batch.from_data_list(s_data).to(device)

        # 任务数过多时随机下采样 query 分子，控制采集耗时
        if max_molecules and len(q_data) > max_molecules:
            sel = np.random.choice(len(q_data), max_molecules, replace=False)
            sel.sort()
            q_data = [q_data[i] for i in sel]

        # ---- 与 MetaLearner.test_step 一致地采样辅助任务 ----
        idx = torch.randint(len(q_data), size=(16,), requires_grad=False, device=device)
        q_data_ = Batch.from_data_list([q_data[int(i)] for i in idx]).to(device)
        mask_task = (
            (~torch.isnan(s_data.y[:, meta_learner.train_task_range])).sum(0).bool()
            | (~torch.isnan(q_data_.y[:, meta_learner.train_task_range])).sum(0).bool()
        )
        with torch.no_grad():
            train_graph_emb = meta_learner.task_emb_get(model, int(task_i), mask_task)
            auxi_tasks, _ = meta_learner.sample_auxiliary(
                train_graph_emb, meta_learner.test_auxi_task_num, mask_task
            )
            auxi_tasks = [meta_learner.train_task_range[ind] for ind in auxi_tasks]

        # ---- 内循环适配 ----
        adapt_q_iter = iter(
            DataLoader(q_data, batch_size=args.test_batch_size, shuffle=True)
        )
        for _ in range(args.inner_update_step):
            adapt_q_data = next(adapt_q_iter)
            sca_adj, gro_adj = meta_learner.compute_similarity_chunk(
                s_data_id, adapt_q_data.id, args.rel_top_k
            )
            adapt_q_data = adapt_q_data.to(device)
            sampled_task = torch.tensor([int(task_i)] + auxi_tasks).to(device)
            s_logit, q_logit, s_label, q_label, _, align_loss = model(
                s_data, adapt_q_data, sca_adj, gro_adj, sampled_task.unsqueeze(0)
            )
            inner_loss = meta_learner.cls_criterion(s_logit, s_label)
            inner_loss = meta_learner.add_view_align_loss(inner_loss, align_loss)
            model.adapt(inner_loss)

        # ---- 在 query 上前向，读取融合权重 ----
        model.eval()
        chunks = []
        with torch.no_grad():
            query_loader = DataLoader(
                q_data, batch_size=args.test_batch_size, shuffle=False
            )
            for iter_q_data in query_loader:
                sca_adj, gro_adj = meta_learner.compute_similarity_chunk(
                    s_data_id, iter_q_data.id, args.rel_top_k
                )
                iter_q_data = iter_q_data.to(device)
                sampled_task = torch.tensor([int(task_i)] + auxi_tasks).to(device)
                model(s_data, iter_q_data, sca_adj, gro_adj, sampled_task.unsqueeze(0))

                alpha = getattr(model, 'last_view_alpha', None)
                if alpha is not None:
                    chunks.append(alpha.detach().cpu().numpy())

        per_task[int(task_i)] = (
            np.concatenate(chunks, axis=0) if chunks else np.zeros((0, NUM_VIEWS))
        )

    return per_task


# ------------------------------------------------------------ 落盘工具 --
def save_weights(path, dataset, n_support, seed, episodes, per_task):
    """把采集到的融合权重存成 ``.npz``。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    task_ids = sorted(per_task.keys())
    payload = {
        'dataset': dataset,
        'n_support': n_support,
        'seed': seed,
        'episodes': episodes,
        'task_ids': np.array(task_ids, dtype=np.int64),
        'alphas': np.stack([per_task[t] for t in task_ids], axis=0)
        if task_ids else np.zeros((0, 0, NUM_VIEWS)),
    }
    np.savez_compressed(path, **payload)
    return payload


def load_weights(path):
    """读回 ``.npz``，返回与 ``save_weights`` 对称的字典。"""
    with np.load(path, allow_pickle=False) as f:
        return {
            'dataset': str(f['dataset']),
            'n_support': int(f['n_support']),
            'seed': int(f['seed']),
            'episodes': int(f['episodes']),
            'task_ids': f['task_ids'],
            'alphas': f['alphas'],
        }
