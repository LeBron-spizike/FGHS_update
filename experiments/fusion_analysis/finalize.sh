#!/usr/bin/env bash
# 等待所有采集任务结束后，自动生成正式图与 CSV 表格视图。

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY=/home/hc/anaconda3/envs/KRGTS/bin/python
N_SUPPORT=${1:-10}
EPISODES=${2:-1000}

echo "[finalize] 等待所有 collect_fusion_weights 进程结束 ..."
# 注意：要同时等 collect 进程和 MUV 队列进程（run_muv_after.sh）都退出。
# 否则在 tox21/sider 都结束、但队列还没拉起 muv 的空档里就会提前出图（数据不全）。
while pgrep -f "collect_fusion_weights.py" >/dev/null 2>&1 \
   || pgrep -f "run_muv_after.sh" >/dev/null 2>&1; do
    sleep 60
done
echo "[finalize] 采集全部结束，开始绘图"

# ---------------------------------------------------------------------
# 完整性检查与补采
# 训练和采集是两步：训练完会存 .pkl，但随后的"采集 α"可能因为显存不足
# 而失败（实测：sider 训练完成后与 muv 并行，采集阶段 CUDA OOM）。
# 此时模型权重还在，用 --ckpt 补采即可，不必重训。
# ---------------------------------------------------------------------
echo ""
echo "[finalize] 采集完整性检查"
for ds in tox21 sider muv; do
    npz="outputs/weights/${ds}_${N_SUPPORT}shot_seed0.npz"
    pkl="outputs/weights/${ds}_${N_SUPPORT}shot_seed0.pkl"
    if [ -f "$npz" ]; then
        echo "  [$ds] 采集数据齐全"
    elif [ -f "$pkl" ]; then
        echo "  [$ds] 缺 .npz（上次采集可能失败），用已存的权重补采 ..."
        "$PY" collect_fusion_weights.py \
            --dataset "$ds" --n_support "$N_SUPPORT" --seed 0 \
            --episodes "$EPISODES" \
            --ckpt "$pkl" \
            --max_molecules_per_task 512 \
            --out_dir outputs/weights \
            || echo "[finalize] 警告：$ds 补采失败"
    else
        echo "  [$ds] 既无 .npz 也无 .pkl —— 该数据集未完成"
    fi
done

ls -la outputs/weights/*.npz 2>/dev/null || echo "[finalize] 警告：没有 .npz 结果"

"$PY" plot_fusion_weights.py \
    --weight_dir outputs/weights \
    --n_support "$N_SUPPORT" \
    --out outputs/figures/fusion_weights.png \
    --csv outputs/figures/fusion_weights.csv

echo ""
echo "[finalize] 早期 checkpoint（ep200）的融合权重分布"
echo "[finalize] —— 这是「动态融合真正生效」的证据；终态反而是坍塌的（见 progress.md §6.12）"
EARLY_DIR="outputs/weights_ep200"
EARLY_EP=200
mkdir -p "$EARLY_DIR"
early_any=0
for ds in tox21 sider muv; do
    snap="outputs/ckpt_snapshots/${ds}_${N_SUPPORT}shot_ep${EARLY_EP}.pkl"
    [ -f "$snap" ] || continue
    early_any=1
    echo "[finalize] 采集 $ds @ ep${EARLY_EP}"
    "$PY" collect_fusion_weights.py \
        --dataset "$ds" --n_support "$N_SUPPORT" --seed 0 \
        --episodes "$EARLY_EP" \
        --ckpt "$snap" \
        --max_molecules_per_task 512 \
        --out_dir "$EARLY_DIR" \
        || echo "[finalize] 警告：$ds 早期 checkpoint 采集失败"
done
if [ "$early_any" = "1" ]; then
    "$PY" plot_fusion_weights.py \
        --weight_dir "$EARLY_DIR" \
        --n_support "$N_SUPPORT" \
        --out outputs/figures/fusion_weights_ep${EARLY_EP}.png \
        --csv outputs/figures/fusion_weights_ep${EARLY_EP}.csv
    "$PY" summarize_results.py \
        --weight_dir "$EARLY_DIR" \
        --out outputs/figures/fusion_summary_ep${EARLY_EP}.md
    # ep200 版三联图：这是**投稿主图** —— 终态版 Panel B 的序列视图已被关掉，没有信息量
    EARLY_SNAP=""
    for ds in tox21 sider muv; do
        s="outputs/ckpt_snapshots/${ds}_${N_SUPPORT}shot_ep${EARLY_EP}.pkl"
        [ -f "$s" ] && { EARLY_SNAP="$s"; break; }
    done
    if [ -n "$EARLY_SNAP" ]; then
        echo "[finalize] ep${EARLY_EP} 版三联图（投稿主图）：$EARLY_SNAP"
        "$PY" make_final_figure.py \
            --weight_dir "$EARLY_DIR" \
            --ckpt "$EARLY_SNAP" \
            --dataset "$(basename "$EARLY_SNAP" | cut -d_ -f1)" \
            --n_support "$N_SUPPORT" \
            --n_show 4 \
            --out outputs/figures/fusion_final_ep${EARLY_EP}.png \
            || echo "[finalize] 警告：ep${EARLY_EP} Panel B 绘制失败"
    else
        echo "[finalize] 警告：找不到 ep${EARLY_EP} checkpoint，跳过早期三联图"
    fi
fi

echo ""
echo "[finalize] 参考图同款三联图（A 雷达 / B token 注意力 / C 热力图）"
PANEL_B_CKPT=""
# 注意：模式必须排除 *.state.pkl —— 训练状态文件也叫 "..._seed0.state.pkl"，
# 会被 "*_seed*.pkl" 误匹配，而它不是纯模型权重，strict=True 加载会失败。
for ds in tox21 sider muv; do
    for c in outputs/weights/${ds}_${N_SUPPORT}shot_seed*.pkl; do
        case "$c" in *.state.pkl) continue ;; esac
        if [ -f "$c" ]; then PANEL_B_CKPT="$c"; break 2; fi
    done
done
if [ -n "$PANEL_B_CKPT" ]; then
    echo "[finalize] Panel B 权重：$PANEL_B_CKPT"
    # Panel B 需要额外显存做一次推理；失败不影响 A/C 两张图
    "$PY" make_final_figure.py \
        --weight_dir outputs/weights \
        --ckpt "$PANEL_B_CKPT" \
        --dataset "$(basename "$PANEL_B_CKPT" | cut -d_ -f1)" \
        --n_support "$N_SUPPORT" \
        --n_show 4 \
        --out outputs/figures/fusion_final.png \
        || echo "[finalize] 警告：Panel B 绘制失败（显存不足？），A/C 图已生成"
else
    echo "[finalize] 警告：找不到 .pkl 模型权重，跳过 Panel B"
fi

echo ""
echo "[finalize] 统计汇总"
"$PY" summarize_results.py \
    --weight_dir outputs/weights \
    --out outputs/figures/fusion_summary.md

echo ""
echo "[finalize] 门控坍塌轨迹测量（逐个里程碑 checkpoint 复测 α）"
mkdir -p outputs/trajectory
for ds in tox21 sider muv; do
    if compgen -G "outputs/ckpt_snapshots/${ds}_${N_SUPPORT}shot_ep*.pkl" > /dev/null; then
        echo "--- [$ds] 轨迹测量"
        "$PY" measure_alpha_trajectory.py \
            --dataset "$ds" --n_support "$N_SUPPORT" --cuda 1 --gpu 0 \
            --max_mol 64 \
            --json_out "outputs/trajectory/${ds}_traj.json" \
            || echo "[finalize] 警告：$ds 轨迹测量失败"
    fi
done
if compgen -G "outputs/trajectory/*_traj.json" > /dev/null; then
    "$PY" plot_alpha_trajectory.py \
        --json outputs/trajectory/*_traj.json \
        --out outputs/figures/alpha_trajectory.png \
        || echo "[finalize] 警告：轨迹图绘制失败"
fi

echo ""
echo "[finalize] 回填 progress.md 的动态性统计表"
"$PY" update_progress_dynamism.py \
    || echo "[finalize] 警告：progress.md 回填失败"

echo "[finalize] 完成"
ls -la outputs/figures/
