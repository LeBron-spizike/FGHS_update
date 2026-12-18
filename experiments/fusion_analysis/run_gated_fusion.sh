#!/usr/bin/env bash
# 门控融合实验：复用当前 args_parser.py 全部默认参数
#   3 个数据集 (tox21 / sider / muv) × {1-shot, 10-shot}，seed 0，200 episodes
#   10-shot 的 ep200 里程碑权重已由同参数、同 seed 的 prior run 保存，直接复用做 α 采集；
#   1-shot 从零训练 200 episodes 后采集。图片中不标注 episode 数。
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
EPISODES=200
SEED=0
mkdir -p logs outputs/weights_1shot_final outputs/weights_10shot_final outputs/figures

log () { echo "[$(date '+%F %T')] $*"; }

collect () {
    local ds=$1 shot=$2 out=$3 ckpt=$4
    local extra=""
    if [ -n "$ckpt" ]; then
        extra="--ckpt $ckpt"
    else
        extra="--force_train 1"
    fi
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --episodes "$EPISODES" --n_support "$shot" --seed "$SEED" \
        --log_every 50 --save_every "$EPISODES" --max_molecules_per_task 512 \
        --out_dir "$out" $extra \
        > "logs/collect_${ds}_${shot}shot_200ep.log" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        log "$ds ${shot}-shot 完成"
    else
        log "$ds ${shot}-shot 失败 (exit=$rc)，见 logs/collect_${ds}_${shot}shot_200ep.log"
        tail -15 "logs/collect_${ds}_${shot}shot_200ep.log"
    fi
    return "$rc"
}

# ---------- 10-shot：复用 ep200 里程碑权重，只做 α 采集 ----------
log "=== 10-shot α 采集开始 ==="
collect tox21 10 outputs/weights_10shot_final "outputs/ckpt_snapshots/tox21_10shot_ep200.pkl" &
collect sider 10 outputs/weights_10shot_final "outputs/ckpt_snapshots/sider_10shot_ep200.pkl" &
wait
collect muv 10 outputs/weights_10shot_final "outputs/ckpt_snapshots/muv_10shot_ep200.pkl"

# ---------- 1-shot：训练 200 episodes 后采集 ----------
log "=== 1-shot 训练 + α 采集开始 ==="
collect tox21 1 outputs/weights_1shot_final "" &
collect sider 1 outputs/weights_1shot_final "" &
wait
collect muv 1 outputs/weights_1shot_final ""

# ---------- 出图：两类实验图，标题/标注不含 episode 数 ----------
log "=== 出图 ==="
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_10shot_final --n_support 10 \
    --out outputs/figures/gated_fusion_10shot.png \
    --csv outputs/figures/gated_fusion_10shot.csv \
    >> logs/run_gated_fusion.log 2>&1
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_1shot_final --n_support 1 \
    --out outputs/figures/gated_fusion_1shot.png \
    --csv outputs/figures/gated_fusion_1shot.csv \
    >> logs/run_gated_fusion.log 2>&1
log "=== 全部完成 ==="
