#!/usr/bin/env bash
# 1-shot 探针实验：验证"坍塌现象"是否依赖 shot 数
#
#   bash run_1shot_probe.sh              # 三个数据集，1000 ep，1-shot，seed 0
#   EPISODES=200 bash run_1shot_probe.sh # 快速版
#
# 与 10-shot 的对照见 progress.md §6.13 / §6.14。
# 产出目录 outputs/weights_1shot/，与 10-shot 的 outputs/weights/ 完全对称，
# 绘图脚本直接 --weight_dir outputs/weights_1shot 即可。

set -u

EPISODES=${EPISODES:-1000}
N_SUPPORT=${N_SUPPORT:-1}
SEED=${SEED:-0}
DATASETS=${DATASETS:-"tox21 sider muv"}
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
RESUME=${RESUME:-1}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p logs outputs/weights_1shot outputs/figures

echo "=============================================================="
echo " 1-shot 探针  episodes=$EPISODES  n_support=$N_SUPPORT  seed=$SEED"
echo "=============================================================="

for ds in $DATASETS; do
    echo ">>> $ds 开始"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" \
        --episodes "$EPISODES" \
        --n_support "$N_SUPPORT" \
        --seed "$SEED" \
        --log_every 50 \
        --save_every 200 \
        --max_molecules_per_task 512 \
        --resume "$RESUME" \
        --out_dir outputs/weights_1shot \
        > "logs/collect_1shot_${ds}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "!!! [$ds] 失败 (exit=$rc)"
        tail -20 "logs/collect_1shot_${ds}.log"
    else
        echo "<<< [$ds] 完成"
        grep -a "三视图平均融合权重" -A 4 "logs/collect_1shot_${ds}.log" | tail -5
    fi
done

echo ">>> 采集单视图消融（门控强制 one-hot 的 meta-test AUROC）"
for ds in $DATASETS; do
    ck="outputs/weights_1shot/${ds}_${N_SUPPORT}shot_seed${SEED}.pkl"
    [ -f "$ck" ] || continue
    for s in 0 1 2; do
        "$PY" eval_per_view.py --ckpt "$ck" --dataset "$ds" \
            --n_support "$N_SUPPORT" --n_query 64 --seed "$s" \
            --out "outputs/diag/${ds}_1shot_perview_seed${s}.json" \
            >> "logs/eval_1shot_${ds}.log" 2>&1
    done
done

echo ">>> 画 1-shot 版分布图"
"$PY" plot_fusion_weights.py \
    --weight_dir outputs/weights_1shot \
    --n_support "$N_SUPPORT" \
    --out outputs/figures/fusion_weights_1shot.png \
    --csv outputs/figures/fusion_weights_1shot.csv
"$PY" summarize_results.py \
    --weight_dir outputs/weights_1shot \
    --out outputs/figures/fusion_summary_1shot.md

echo "全部完成"
