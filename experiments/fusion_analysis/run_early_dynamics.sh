#!/usr/bin/env bash
# 抓取门控**动态阶段**的证据。
#
# 背景（progress.md §6.12）：门控在长训练下会饱和坍塌到"只用元素视图"。
# Tox21 的 ep200 快照还保留着动态阶段（逐分子熵 std = 0.170），
# 但 SIDER 在 ep200 就已经塌了（更早），MUV 未知 ——
# 而里程碑快照的粒度是 200 episode，抓不到"刚好看一眼就塌掉"的过程。
#
# 本脚本做的是：**短跑 + 高频存权重**，把早期轨迹的采样密度提上来。
#
#   bash run_early_dynamics.sh                 # 三个数据集各跑 100 ep，每 10 ep 存一次
#   EPISODES=200 bash run_early_dynamics.sh    # 跑长一点
#   DATASETS="sider muv" bash run_early_dynamics.sh
#
# 产出：outputs/early_dyn/{ds}_10shot_seed0.pkl（多个）+ 可直接喂给
#       measure_alpha_trajectory.py 的权重文件。
# 注意：训练是**从零开始**的（不加载终态权重），所以这是"另一次独立训练"，
#       用来观察早期动态性，不是续跑主实验。

set -u

EPISODES=${EPISODES:-100}
SAVE_EVERY=${SAVE_EVERY:-10}
N_SUPPORT=${N_SUPPORT:-10}
DATASETS=${DATASETS:-"tox21 sider muv"}
PY=${PY:-/home/hc/anaconda3/envs/KRGTS/bin/python}

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
OUT="outputs/early_dyn"
SNAPS="outputs/early_dyn_snapshots"
ALPHAS="outputs/early_dyn_alphas"
mkdir -p "$OUT" "$SNAPS" "$ALPHAS" logs

echo "=============================================================="
echo " 早期动态性抓取  episodes=$EPISODES  save_every=$SAVE_EVERY"
echo " datasets: $DATASETS"
echo " 权重目录: $OUT   快照: $SNAPS   α: $ALPHAS"
echo "=============================================================="

# 快照监听要先起来（训练还没开始时它会因"没有采集进程"退出，所以用 --keep_alive）
"$PY" snapshot_ckpts.py "$SNAPS" \
    --datasets "$(echo $DATASETS | tr ' ' ',')" \
    --weight_dir "$OUT" \
    --log_pattern "logs/early_dyn_{ds}.log" \
    --interval 10 --keep_alive > logs/early_dyn_snapshot.log 2>&1 &
SNAP_PID=$!
trap 'kill $SNAP_PID 2>/dev/null' EXIT
echo "[snapshot] 监听进程 PID $SNAP_PID"

for ds in $DATASETS; do
    echo ""
    echo ">>> [$ds] 开始"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" \
        --episodes "$EPISODES" \
        --n_support "$N_SUPPORT" \
        --seed 0 \
        --log_every 10 \
        --save_every "$SAVE_EVERY" \
        --max_molecules_per_task 64 \
        --out_dir "$OUT" \
        --force_train 1 \
        > "logs/early_dyn_${ds}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "!!! [$ds] 失败 (exit=$rc)"; tail -20 "logs/early_dyn_${ds}.log"
    else
        echo "<<< [$ds] 完成"
    fi
done

kill $SNAP_PID 2>/dev/null
trap - EXIT

echo ""
echo "=== 逐个快照采集 α（观察早期动态性）==="
for snap in "$SNAPS"/*_ep*.pkl; do
    [ -f "$snap" ] || continue
    ds=$(basename "$snap" | cut -d_ -f1)
    ep=$(basename "$snap" | sed -n 's/.*_ep\([0-9]*\)\.pkl/\1/p')
    echo "--- $ds @ ep$ep"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --n_support "$N_SUPPORT" --seed 0 \
        --episodes "$ep" --ckpt "$snap" \
        --max_molecules_per_task 64 \
        --out_dir "$ALPHAS/${ds}_ep${ep}" \
        > "logs/early_dyn_alpha_${ds}_ep${ep}.log" 2>&1 \
        || echo "    采集失败，见 logs/early_dyn_alpha_${ds}_ep${ep}.log"
done

echo ""
echo "产出的快照（可直接喂给 measure_alpha_trajectory.py --snap_dir）："
ls -1 "$SNAPS"/*.pkl 2>/dev/null | sed 's/^/  /'
echo "产出的 α："
ls -1 "$ALPHAS"/*/*.npz 2>/dev/null | sed 's/^/  /'
