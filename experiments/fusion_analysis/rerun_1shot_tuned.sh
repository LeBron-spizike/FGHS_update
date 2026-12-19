#!/usr/bin/env bash
# 针对 1-shot 的 tox21 / muv 调参重跑：更早、更强地施加门控正则
#   相对原改进版的改动：warmup 0.5→0.1，entropy 0.01→0.05，balance 0.05→0.1
#   输出到独立目录 weights_1shot_tuned，图名带 _tuned，保留原改进版作对照
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TUNED_ARGS="--gate_temperature 2.0 --gate_entropy_w 0.05 --gate_balance_w 0.1 --gate_view_drop 0.1 --gate_warmup_ratio 0.1"

log () { echo "[$(date '+%F %T')] $*"; }
mkdir -p outputs/weights_1shot_tuned outputs/figures

log "=== 调参重跑 1-shot tox21 / muv：$TUNED_ARGS ==="
for ds in tox21 muv; do
    log ">>> [$ds] 1-shot 调参重跑"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --episodes 200 --n_support 1 --seed 0 \
        --log_every 50 --save_every 200 --max_molecules_per_task 512 \
        --force_train 1 --out_dir outputs/weights_1shot_tuned \
        $TUNED_ARGS \
        > "logs/tuned_1shot_${ds}.log" 2>&1
    local_rc=$?
    if [ "$local_rc" -eq 0 ]; then
        log "<<< [$ds] 完成"
        grep -a "三视图平均融合权重" -A 4 "logs/tuned_1shot_${ds}.log" | tail -5
    else
        log "!!! [$ds] 失败 (exit=$local_rc)"
        tail -15 "logs/tuned_1shot_${ds}.log"
    fi
done

# 只重跑 tox21 / muv：sider 原改进版已有效（逐分子熵 0.84），不动它
# 注意：tuned 目录只有 tox21/muv，出图脚本会自动跳过 sider

# 出 tuned 1-shot 图
log "出 tuned 1-shot 图"
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_1shot_tuned --n_support 1 \
    --out outputs/figures/gated_fusion_1shot_tuned.png \
    --csv outputs/figures/gated_fusion_1shot_tuned.csv >> logs/tuned_plots.log 2>&1

log "=== 完成 ==="
