#!/usr/bin/env bash
# 1-shot 最终统一版：tuned 参数 + alpha floor，覆盖 weights_1shot_tuned
#   参数：temp2 / ent0.05 / bal0.1 / drop0.1 / warmup0.1 / floor0.1
#   三数据集统一口径，解决 (1) muv T3-5 元素视图权重为 0 (2) tuned 图缺 sider
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ARGS="--gate_temperature 2.0 --gate_entropy_w 0.05 --gate_balance_w 0.1 \
      --gate_view_drop 0.1 --gate_warmup_ratio 0.1 --gate_alpha_floor 0.1"

log () { echo "[$(date '+%F %T')] $*"; }
mkdir -p outputs/weights_1shot_tuned outputs/figures

log "=== 1-shot 最终统一版（tuned + floor 0.1）==="
for ds in tox21 sider muv; do
    log ">>> [$ds] 1-shot"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --episodes 200 --n_support 1 --seed 0 \
        --log_every 50 --save_every 200 --max_molecules_per_task 512 \
        --force_train 1 --out_dir outputs/weights_1shot_tuned \
        $ARGS \
        > "logs/final_1shot_${ds}.log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
        log "<<< [$ds] 完成"
        grep -a "三视图平均融合权重" -A 4 "logs/final_1shot_${ds}.log" | tail -5
    else
        log "!!! [$ds] 失败 (exit=$rc)"; tail -15 "logs/final_1shot_${ds}.log"
    fi
done

log "出最终 1-shot 图（三数据集齐全）"
"$PY" plot_fusion_weights.py --weight_dir outputs/weights_1shot_tuned --n_support 1 \
    --out outputs/figures/gated_fusion_1shot_tuned.png \
    --csv outputs/figures/gated_fusion_1shot_tuned.csv >> logs/final_plots.log 2>&1

"$PY" compare_gate.py > logs/final_compare.log 2>&1 || log "对比表更新失败"
log "=== 完成 ==="
