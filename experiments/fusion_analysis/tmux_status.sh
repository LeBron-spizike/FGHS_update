#!/usr/bin/env bash
# 查看 tmux 会话与训练进度（不进入会话）。
#
#   bash tmux_status.sh

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

echo "================ tmux 会话 ================"
tmux ls 2>/dev/null || echo "（没有 tmux 会话）"

echo
echo "================ 采集进程 ================"
ps -eo pid,etime,rss,cmd | grep "[c]ollect_fusion_weights.py" \
    | sed 's/--max_molecules_per_task.*//' || true

echo
echo "================ 各数据集进度 ================"
for d in tox21 sider muv; do
    ep=$(grep -ao 'episode [0-9]* |' "logs/collect_${d}.log" 2>/dev/null \
         | tail -1 | grep -o '[0-9]*' | head -1)
    loss=$(grep -a 'episode ' "logs/collect_${d}.log" 2>/dev/null \
           | tail -1 | sed 's/.*| //')
    printf "  %-6s episode %-6s  %s\n" "$d" "${ep:-—}" "${loss:-}"
done

echo
echo "================ 里程碑快照 ================"
ls -1 outputs/ckpt_snapshots/ 2>/dev/null | sed 's/^/  /' || echo "  （无）"

echo
echo "================ 可续跑的训练状态 ================"
ls -lh outputs/weights/*.state.pkl 2>/dev/null | awk '{print "  "$5"\t"$9}' \
    || echo "  （暂无 .state.pkl —— 旧版代码只存模型权重）"

echo
echo "================ 产出图 ================"
ls -lh outputs/figures/ 2>/dev/null | tail -n +2 | awk '{print "  "$5"\t"$9}' \
    || echo "  （无）"

echo
echo "================ 显存 ================"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits \
    | awk -F', ' '{printf "  已用 %d MiB / 共 %d MiB（空闲 %d MiB）\n", $1, $2, $2-$1}'
