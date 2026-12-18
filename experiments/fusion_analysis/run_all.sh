#!/usr/bin/env bash
# 三视图动态融合权重分布实验：三个数据集一键跑
#
#   bash run_all.sh              # 默认 1000 episodes / 10-shot / seed 0
#   bash run_all.sh 1000 10      # 指定 episodes 与 n_support
#   bash run_all.sh 1000 10 1    # 再指定 seed
#
# 用法：本脚本应在 experiments/fusion_analysis/ 目录下执行。
#
# GPU 显存说明：MUV 有 93 127 个分子，指纹/序列特征常驻 GPU（数 GB），
# 三个数据集同时跑会 CUDA OOM。因此这里让 tox21 / sider 并行（数据量小），
# MUV 单独跑（显存峰值低、且独占时最快）。

set -u

EPISODES=${1:-1000}
N_SUPPORT=${2:-10}
SEED=${3:-0}
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
RESUME=${RESUME:-1}          # 1 = 中断后自动从上次 episode 续跑

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p logs outputs/weights outputs/figures

collect () {
    local ds=$1
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" \
        --episodes "$EPISODES" \
        --n_support "$N_SUPPORT" \
        --seed "$SEED" \
        --log_every 50 \
        --save_every 200 \
        --max_molecules_per_task 512 \
        --resume "$RESUME" \
        > "logs/collect_${ds}.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "!!! [$ds] 失败 (exit=$rc)，详见 logs/collect_${ds}.log"
        tail -20 "logs/collect_${ds}.log"
    else
        echo "<<< [$ds] 完成"
        grep -a "三视图平均融合权重" -A 4 "logs/collect_${ds}.log" | tail -5
    fi
}

echo "=============================================================="
echo " 三视图动态融合权重采集  episodes=$EPISODES  n_support=$N_SUPPORT  seed=$SEED"
echo "=============================================================="

# ---- 第一批：tox21 / sider 并行 ----
echo ">>> [tox21] [sider] 并行开始"
collect tox21 &
pid_tox21=$!
collect sider &
pid_sider=$!
wait $pid_tox21 $pid_sider

# ---- 第二批：muv 单独跑（显存） ----
echo ">>> [muv] 开始（独占显存）"
collect muv

echo "=============================================================="
echo " 绘图"
echo "=============================================================="
"$PY" plot_fusion_weights.py \
    --weight_dir outputs/weights \
    --n_support "$N_SUPPORT" \
    --out outputs/figures/fusion_weights.png \
    --csv outputs/figures/fusion_weights.csv
