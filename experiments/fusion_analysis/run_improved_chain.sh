#!/usr/bin/env bash
# 门控融合改进实验（串行，避免显存 OOM）
#
# 阶段：
#   0. 等待当前基线采集进程结束
#   1. 串行补跑 10-shot 基线 tox21 / sider（此前并行 OOM 失败）
#   2. 出基线两类实验图（1-shot / 10-shot，图中不写 episode 数）
#   3. 串行跑改进版 6 个配置（3 数据集 × 2 shot）
#   4. 出改进两类实验图 + 坍塌指标对比表
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
EPISODES=200
SEED=0

# 改进参数（文献依据见 progress.md 与本次调研）：
#   温度 2.0 软化 softmax；熵奖励 0.01；batch 均衡 0.05；
#   视图丢弃 0.1（仅训练期）；warmup 0.5（后半程才施加正则）
GATE_ARGS="--gate_temperature 2.0 --gate_entropy_w 0.01 --gate_balance_w 0.05 --gate_view_drop 0.1 --gate_warmup_ratio 0.5"

mkdir -p logs outputs/weights_1shot_final outputs/weights_10shot_final \
         outputs/weights_1shot_improved outputs/weights_10shot_improved \
         outputs/figures

log () { echo "[$(date '+%F %T')] $*"; }

wait_collect () {
    log "等待现有采集进程结束 ..."
    while pgrep -f "collect_fusion_weights.py" >/dev/null 2>&1; do
        sleep 60
    done
    log "采集进程已全部结束"
}

collect_one () {
    local ds=$1 shot=$2 out=$3 ckpt=$4; shift 4
    local extra=""
    if [ -n "$ckpt" ]; then extra="--ckpt $ckpt"; else extra="--force_train 1"; fi
    log ">>> [$ds] ${shot}-shot -> $out"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --episodes "$EPISODES" --n_support "$shot" --seed "$SEED" \
        --log_every 50 --save_every "$EPISODES" --max_molecules_per_task 512 \
        --out_dir "$out" $extra "$@" \
        > "logs/chain_${ds}_${shot}shot.out.log" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        log "<<< [$ds] ${shot}-shot 完成"
        grep -a "三视图平均融合权重" -A 4 "logs/chain_${ds}_${shot}shot.out.log" | tail -5
    else
        log "!!! [$ds] ${shot}-shot 失败 (exit=$rc)"
        tail -15 "logs/chain_${ds}_${shot}shot.out.log"
    fi
    return "$rc"
}

plot_pair () {
    local wdir=$1 tag=$2
    log "出图：$tag"
    "$PY" plot_fusion_weights.py --weight_dir "$wdir" --n_support 10 \
        --out "outputs/figures/gated_fusion_10shot${tag}.png" \
        --csv "outputs/figures/gated_fusion_10shot${tag}.csv" \
        >> logs/chain_plot.log 2>&1
    "$PY" plot_fusion_weights.py --weight_dir "$wdir" --n_support 1 \
        --out "outputs/figures/gated_fusion_1shot${tag}.png" \
        --csv "outputs/figures/gated_fusion_1shot${tag}.csv" \
        >> logs/chain_plot.log 2>&1
}

# ---------------- 阶段 0 ----------------
wait_collect

# ---------------- 阶段 1：补跑 10-shot 基线（串行）----------------
log "=== 阶段 1：补跑 10-shot 基线 tox21 / sider ==="
collect_one tox21 10 outputs/weights_10shot_final ""
collect_one sider 10 outputs/weights_10shot_final ""

# ---------------- 阶段 2：基线两类图 ----------------
log "=== 阶段 2：基线两类实验图 ==="
plot_pair outputs/weights_10shot_final ""      # gated_fusion_10shot.png
plot_pair outputs/weights_1shot_final ""       # gated_fusion_1shot.png

# ---------------- 阶段 3：改进版 6 配置（串行）----------------
log "=== 阶段 3：改进版训练（$GATE_ARGS）==="
for shot in 10 1; do
    if [ "$shot" -eq 10 ]; then outdir=outputs/weights_10shot_improved
    else outdir=outputs/weights_1shot_improved; fi
    for ds in tox21 sider muv; do
        collect_one "$ds" "$shot" "$outdir" "" $GATE_ARGS
    done
done

# ---------------- 阶段 4：改进两类图 + 对比表 ----------------
log "=== 阶段 4：改进两类实验图与对比 ==="
plot_pair outputs/weights_10shot_improved "_improved"
plot_pair outputs/weights_1shot_improved "_improved"
"$PY" compare_gate.py > logs/chain_compare.log 2>&1 || log "对比表生成失败，见 logs/chain_compare.log"

log "=== 全部完成 ==="
ls -la outputs/figures/ | tail -20
