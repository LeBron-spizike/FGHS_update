#!/usr/bin/env bash
# 主实验（run.py）串行队列：三个数据集 × {1-shot, 10-shot}，每次只跑一个，跑完自动下一个。
# 参数：eval_step=20；tox21/sider 2000 轮，muv 1000 轮。
# 用法：
#   bash run_main_queue.sh            # 在 tmux 里顺序跑完 6 个配置
# 日志：logs/main/{dataset}_{shot}shot.log；队列日志：logs/main/queue.log
# 结果：run.py 自动追加到 result/{dataset}_{1|10}shot.txt

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
EVAL_STEP=${EVAL_STEP:-20}
mkdir -p logs/main result

run_one () {
    local ds=$1 shot=$2 num=$3 episodes=$4
    local tag="${ds}_${shot}shot"
    local log="logs/main/${tag}.log"
    echo "[queue] $(date '+%F %T') START ${tag} (auxi=$num episode=$episodes eval_step=$EVAL_STEP)"
    "$PY" -u run.py \
        --dataset "$ds" \
        --n_support "$shot" \
        --episode "$episodes" \
        --eval_step "$EVAL_STEP" \
        --train_auxi_task_num "$num" \
        --test_auxi_task_num "$num" \
        > "$log" 2>&1
    local rc=$?
    echo "[queue] $(date '+%F %T') END   ${tag} rc=$rc"
    tail -n 5 "$log" 2>/dev/null | sed 's/^/    /'
}

run_one tox21 1 7 2000
run_one tox21 10 7 2000
run_one sider 1 17 2000
run_one sider 10 17 2000
run_one muv 1 2 1000
run_one muv 10 2 1000

echo "[queue] $(date '+%F %T') ALL DONE"
