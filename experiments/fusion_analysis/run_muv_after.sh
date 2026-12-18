#!/usr/bin/env bash
# 等到显存够用时启动 MUV 的采集任务。
#
# 背景：MUV 有 93 127 个分子，指纹/序列特征常驻 GPU，比 tox21 / sider 多约 2 GB。
# 三个采集进程同时跑会 CUDA OOM（实测 tox21 8 GB + sider 11 GB + muv ≈ 10 GB > 24 GB），
# 所以这里不按"等谁跑完"来判断，而是**按当前空闲显存**判断。
#
# 若中途仍然 OOM，会退避后重试（最多 3 次）。

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PY=/home/hc/anaconda3/envs/KRGTS/bin/python
EPISODES=${1:-1000}
N_SUPPORT=${2:-10}
SEED=${3:-0}
NEED_MB=${NEED_MB:-12000}      # 启动 MUV 所需的最低空闲显存 (MiB)
MAX_RETRY=${MAX_RETRY:-3}
RESUME=${RESUME:-1}             # 1 = 中断后自动从上次 episode 续跑

free_mb () {
    nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
        | head -1 | awk -F', ' '{print $1-$2}'
}

echo "[queue] 等待空闲显存 >= ${NEED_MB} MiB ..."
while true; do
    free=$(free_mb)
    running=$(pgrep -fc "collect_fusion_weights.py" || true)
    echo "[queue] 空闲 ${free} MiB，采集进程 ${running} 个"
    if [ "$free" -ge "$NEED_MB" ]; then
        break
    fi
    sleep 60
done

for attempt in $(seq 1 $MAX_RETRY); do
    echo "[queue] 开始 muv（第 ${attempt}/${MAX_RETRY} 次尝试）"
    "$PY" collect_fusion_weights.py \
        --dataset muv \
        --episodes "$EPISODES" \
        --n_support "$N_SUPPORT" \
        --seed "$SEED" \
        --log_every 50 \
        --save_every 200 \
        --max_molecules_per_task 512 \
        --resume "$RESUME" \
        > logs/collect_muv.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        echo "[queue] <<< muv 完成"
        grep -a "三视图平均融合权重" -A 4 logs/collect_muv.log | tail -5
        break
    fi
    if grep -aqE "OutOfMemoryError|CUDA out of memory" logs/collect_muv.log; then
        echo "[queue] !!! muv 因显存不足失败，退避 5 分钟后重试"
        NEED_MB=$((NEED_MB + 2000))
        sleep 300
        continue
    fi
    echo "[queue] !!! muv 失败 (exit=$rc)，非显存原因"
    tail -20 logs/collect_muv.log
    break
done
