#!/usr/bin/env python
"""快照监听：把采集过程中的模型权重按 episode 里程碑备份一份。

背景：collect_fusion_weights.py 每 save_every 个 episode 把权重写到同一个文件，
下一次会覆盖它。这个脚本在权重文件发生变化时把它另存为
``ckpt_ep{N}.pkl``，这样即使训练被打断/结束，各个里程碑的模型都还在，
可以随时用 ``--ckpt`` 采集任意一个里程碑的融合权重。

**episode 编号的取法**：权重文件内容对应的 episode = 「日志中时间戳 ≤ 文件 mtime
的最后一条 episode 记录」。直接取日志最后一行会偏大（日志按 log_every 间隔写，
常常比权重要新）。

用法：python snapshot_ckpts.py [输出目录]
"""

import argparse
import glob
import os
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EP_RE = re.compile(r'episode (\d+)')
TS_RE = re.compile(r'(\d{2}/\d{2}/\d{2}) (\d{2}:\d{2}:\d{2})')


def episode_at(log_path, mtime):
    """返回「日志中时间戳 <= mtime 的最后一条 episode 记录」的 episode 号。"""
    best = 0
    try:
        with open(log_path, encoding='utf-8', errors='ignore') as f:
            for line in f:
                m = EP_RE.search(line)
                if not m:
                    continue
                t = TS_RE.search(line)
                if not t:
                    continue
                ts = time.mktime(time.strptime(
                    t.group(1) + ' ' + t.group(2), '%m/%d/%y %H:%M:%S'))
                if ts <= mtime + 1:
                    best = max(best, int(m.group(1)))
    except OSError:
        pass
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', default=os.path.join(HERE, 'outputs/ckpt_snapshots'))
    parser.add_argument('--interval', default=30, type=int)
    parser.add_argument('--datasets', default='tox21,sider,muv')
    parser.add_argument('--n_support', default=10, type=int)
    parser.add_argument('--weight_dir', default=None,
                        help='被监听的权重目录（默认 outputs/weights）')
    parser.add_argument('--log_pattern', default=None,
                        help='训练日志路径模板，{ds} 会被替换成数据集名'
                             '（默认 logs/collect_{ds}.log）')
    parser.add_argument('--once', action='store_true', help='只扫一轮就退出')
    parser.add_argument('--keep_alive', action='store_true',
                        help='即使当前没有采集进程也继续监听'
                             '（用于先起监听、后起训练的场景）')
    args = parser.parse_args()

    weight_dir = args.weight_dir or os.path.join(HERE, 'outputs/weights')
    log_pattern = args.log_pattern or os.path.join(HERE, 'logs/collect_{ds}.log')

    os.makedirs(args.out, exist_ok=True)
    snap_mtime = {}

    while True:
        running = subprocess_count()
        for ds in args.datasets.split(','):
            f = os.path.join(weight_dir,
                             '%s_%dshot_seed0.pkl' % (ds, args.n_support))
            if not os.path.exists(f):
                continue
            mtime = int(os.path.getmtime(f))
            # 文件第一次出现、或内容有更新，都要快照
            if snap_mtime.get(ds) == mtime:
                continue
            ep = episode_at(log_pattern.format(ds=ds), mtime)
            dst = os.path.join(args.out, '%s_%dshot_ep%d.pkl' % (ds, args.n_support, ep))
            shutil.copyfile(f, dst)
            print('[snapshot] %s episode %d -> %s' % (ds, ep, dst), flush=True)
            snap_mtime[ds] = mtime

        if args.once or (running == 0 and not args.keep_alive):
            break
        time.sleep(args.interval)

    print('[snapshot] 采集进程已全部结束，退出', flush=True)


def subprocess_count():
    """正在运行的采集进程数（用 /proc 扫描，避免依赖 pgrep 的模式匹配）。"""
    n = 0
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            with open(p, 'rb') as f:
                cmd = f.read().decode('utf-8', 'ignore')
        except OSError:
            continue
        if 'collect_fusion_weights.py' in cmd and 'python' in cmd:
            n += 1
    return n


if __name__ == '__main__':
    sys.exit(main())
