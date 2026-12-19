#!/usr/bin/env bash
# 补采 sider 10-shot（基线 + 改进），用已训练的权重，降低分子数避免采集阶段 CUDA OOM
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log () { echo "[$(date '+%F %T')] $*"; }

recover () {
    local tag=$1 dir=$2 ckpt=$3; shift 3
    log ">>> 补采 sider 10-shot [$tag]"
    "$PY" collect_fusion_weights.py \
        --dataset sider --n_support 10 --seed 0 --episodes 200 \
        --ckpt "$ckpt" --out_dir "$dir" \
        --max_molecules_per_task 128 \
        "$@" \
        > "logs/recover_sider_10shot_${tag}.log" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
        log "<<< [$tag] 补采完成"
        grep -a "三视图平均融合权重" -A 4 "logs/recover_sider_10shot_${tag}.log" | tail -5
    else
        log "!!! [$tag] 补采失败 (exit=$rc)"
        tail -20 "logs/recover_sider_10shot_${tag}.log"
    fi
    return "$rc"
}

# 基线：无门控参数（默认关闭）
recover baseline outputs/weights_10shot_final \
    outputs/weights_10shot_final/sider_10shot_seed0.pkl

# 改进：与训练时一致的门控参数
recover improved outputs/weights_10shot_improved \
    outputs/weights_10shot_improved/sider_10shot_seed0.pkl \
    --gate_temperature 2.0 --gate_entropy_w 0.01 --gate_balance_w 0.05 \
    --gate_view_drop 0.1 --gate_warmup_ratio 0.5

# 重出 10-shot 两类图（现在三数据集齐全）
log "重出 10-shot 两类图"
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_10shot_final --n_support 10 \
    --out outputs/figures/gated_fusion_10shot.png \
    --csv outputs/figures/gated_fusion_10shot.csv >> logs/recover_plots.log 2>&1
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_10shot_improved --n_support 10 \
    --out outputs/figures/gated_fusion_10shot_improved.png \
    --csv outputs/figures/gated_fusion_10shot_improved.csv >> logs/recover_plots.log 2>&1

# 更新对比表
"$PY" compare_gate.py > logs/recover_compare.log 2>&1 || log "对比表更新失败"
log "=== 完成 ==="
