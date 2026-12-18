#!/usr/bin/env bash
# 多 seed 采集：同一 (数据集, shot) 下的多个 seed 会落成
#   outputs/weights/{dataset}_{n}shot_seed{seed}.npz
# 绘图与 summarize_results.py 会自动按 (dataset, shot) 合并（沿分子维拼接）。
#
#   bash run_seeds.sh                 # 默认 seed 0 1 2，三个数据集
#   bash run_seeds.sh 1 2             # 只跑 seed 1 / 2
#   DATASETS="tox21 sider" bash run_seeds.sh     # 只跑小数据集（省显存/时间）
#   EPISODES=500 N_SUPPORT=1 bash run_seeds.sh   # 1-shot
#
# 显存策略同 run_all.sh：tox21 / sider 并行，MUV 独占显存。
# 已存在的 (数据集, seed) 结果会跳过（FORCE=1 可强制重跑）。

set -u

EPISODES=${EPISODES:-1000}
N_SUPPORT=${N_SUPPORT:-10}
DATASETS=${DATASETS:-"tox21 sider muv"}
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}
FORCE=${FORCE:-0}
RESUME=${RESUME:-1}          # 1 = 中断后自动从上次 episode 续跑

if [ $# -gt 0 ]; then
    SEEDS="$*"
else
    SEEDS="0 1 2"
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p logs outputs/weights outputs/figures

has_ds () { case " $DATASETS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

npz_path () { echo "outputs/weights/$1_${N_SUPPORT}shot_seed$2.npz"; }

collect () {
    local ds=$1 seed=$2
    local out; out="$(npz_path "$ds" "$seed")"
    if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
        echo "--- [$ds seed=$seed] 已存在，跳过（$out）"
        return 0
    fi
    echo "--- [$ds seed=$seed] 开始：$EPISODES episodes / $N_SUPPORT-shot"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" \
        --episodes "$EPISODES" \
        --n_support "$N_SUPPORT" \
        --seed "$seed" \
        --log_every 50 \
        --save_every 200 \
        --max_molecules_per_task 512 \
        --resume "$RESUME" \
        > "logs/collect_${ds}_seed${seed}.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "!!! [$ds seed=$seed] 失败 (exit=$rc)，详见 logs/collect_${ds}_seed${seed}.log"
        tail -20 "logs/collect_${ds}_seed${seed}.log"
    else
        echo "<<< [$ds seed=$seed] 完成"
    fi
}

echo "=============================================================="
echo " 多 seed 采集  episodes=$EPISODES  n_support=$N_SUPPORT"
echo " seeds: $SEEDS"
echo " datasets: $DATASETS"
echo "=============================================================="

for seed in $SEEDS; do
    echo ""
    echo "############ seed=$seed ############"

    # ---- 第一批：tox21 / sider 并行（数据量小，显存 ~8-11 GB） ----
    pids=""
    for ds in tox21 sider; do
        has_ds "$ds" || continue
        collect "$ds" "$seed" &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done

    # ---- 第二批：muv 单独跑（独占显存） ----
    if has_ds muv; then
        collect muv "$seed"
    fi
done

echo ""
echo "=============================================================="
echo " 汇总"
echo "=============================================================="
"$PY" summarize_results.py \
    --weight_dir outputs/weights \
    --out outputs/figures/fusion_summary.md

"$PY" plot_fusion_weights.py \
    --weight_dir outputs/weights \
    --n_support "$N_SUPPORT" \
    --out outputs/figures/fusion_weights.png \
    --csv outputs/figures/fusion_weights.csv
