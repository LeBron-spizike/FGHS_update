#!/usr/bin/env bash
# 在 tmux 会话里跑实验 —— 断网 / 关掉 SSH 窗口都不会中断训练。
#
# 用法
# ----
#   bash tmux_run.sh                                  # 默认：跑 run_all.sh（1000 ep / 10-shot / seed 0）
#   bash tmux_run.sh "bash run_seeds.sh 1 2"          # 跑任意命令
#   SESSION=exp2 bash tmux_run.sh "bash run_all.sh 500 10 1"
#   ATTACH=0 bash tmux_run.sh "..."                   # 只启动，不进入（脚本里跑）
#
# 之后随时可以：
#   tmux attach -t fusion        # 进去看
#   tmux ls                      # 看有哪些会话
#   Ctrl-b d                     # 脱离（不停止任务）
#
# 说明：会话里跑的命令结束后会保留一个 shell，不会自动关掉，
#      这样可以查看退出码与日志；不需要时 `tmux kill-session -t fusion`。

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION=${SESSION:-fusion}
CMD=${1:-"bash run_all.sh 1000 10 0"}
ATTACH=${ATTACH:-1}

if ! command -v tmux >/dev/null 2>&1; then
    echo "!! 没装 tmux，请先： sudo apt install tmux"
    exit 1
fi

# 会话里执行的完整命令：切到实验目录 → 跑命令 → 打印退出码 → 留在 shell 里
RUNNER="cd '$HERE' && ($CMD); rc=\$?; echo; echo \"[fusion_analysis] 命令退出码 = \$rc\"; exec bash"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[tmux] 会话 '$SESSION' 已存在，在其中执行：$CMD"
    tmux send-keys -t "$SESSION" "$RUNNER" Enter
else
    echo "[tmux] 新建会话 '$SESSION'，执行：$CMD"
    tmux new-session -d -s "$SESSION" -c "$HERE"
    tmux send-keys -t "$SESSION" "$RUNNER" Enter
fi

echo "[tmux] 查看进度： tmux attach -t $SESSION"
echo "[tmux] 脱离而不停止： Ctrl-b 然后按 d"

if [ "$ATTACH" = "1" ]; then
    exec tmux attach -t "$SESSION"
fi
