# YOLO 300 轮对照训练（排查 4.1：l/x 不如 n）

代码：分支 `claude/yolo-detr-comparison-8ug0tc`，`--epochs` 参数在提交 b3965e3 加入。

## 1. 同步到服务器

只有 `rtdetr_vs_yolo26/train_yolo.py` 需要更新。它是在你服务器版本上加了一个 `--epochs` 参数，其余内容不变。
`yolo_training_adapter.py` 和 `tests/test_yolo_training_adapter.py` 与服务器上的一致，只是补进了仓库。

同步后先跑一遍：

```bash
bash rtdetr_vs_yolo26/run.sh checks      # 应为 61 个测试全部通过
```

## 2. 设计：2×2，全部 300 轮，seed 42

| 顺序 | 运行 | 模型 | 物理 batch | 用途 |
|---|---|---|---|---|
| 1 | A4_b6_e300 | YOLO26-l | 6 | 关键一组：l 用 batch 6 能否超过 n |
| 2 | A4_b3_e300 | YOLO26-l | 3 | 和 1 比，看 BN 的影响 |
| 3 | A3_b6_e300 | YOLO26-n | 6 | 和 1 比，确认同条件下 l 与 n 谁高 |
| 4 | A3_b3_e300 | YOLO26-n | 3 | 和 3 比，看 n 是否也受 BN 影响 |

为什么四组都要跑：你要求全部改成 300 轮后，原来的 200 轮结果不能直接和新结果比。不然一组里同时变了 batch 和轮数，分不清是哪个起的作用。
有了这四组，再加上已有的 200 轮 A3_s42（batch 6）和 A4_s42（batch 3），就能把 batch 和轮数两个因素分开。

YOLO26-x 不在这一批。batch 6 放不下，按原计划等 BN 结论出来再商量。如果你想顺便看 x 延长到 300 轮的效果，可以加第 5 组 A5 batch 3，约 11 小时。

## 3. 命令

```bash
cd <仓库根目录>
D=outputs/rtdetr_vs_yolo26/diagnostics
bash rtdetr_vs_yolo26/run.sh train A4 --seed 42 --batch-size 6 --epochs 300 --output $D/A4_b6_e300_s42
bash rtdetr_vs_yolo26/run.sh train A4 --seed 42 --batch-size 3 --epochs 300 --output $D/A4_b3_e300_s42
bash rtdetr_vs_yolo26/run.sh train A3 --seed 42 --batch-size 6 --epochs 300 --output $D/A3_b6_e300_s42
bash rtdetr_vs_yolo26/run.sh train A3 --seed 42 --batch-size 3 --epochs 300 --output $D/A3_b3_e300_s42

# 每组训练完后，last 和 best 都评一次
for r in A4_b6 A4_b3 A3_b6 A3_b3; do
  e=${r%%_*}
  bash rtdetr_vs_yolo26/run.sh evaluate $e --run $D/${r}_e300_s42
  bash rtdetr_vs_yolo26/run.sh evaluate $e --run $D/${r}_e300_s42 --weights best
done
```

说明：

- 轮数和矩阵里的 200 不同时，必须给单独的 `--output`。不给的话，脚本会直接报错退出，以免覆盖正式结果目录。
- `comparison_run.json` 里会记下 `matrix_epochs: 200` 和 `epochs_override: true`。
- 中断后加 `--resume` 续训，其余参数保持一样。
- 余弦学习率会按 300 轮重新拉伸。close_mosaic 仍然是最后 20 轮，从第 281 轮开始关闭 mosaic。
- 如果 l 在 batch 6 下显存不够，adapter 会直接报 OOM 并停下，不会偷偷把 batch 降低。这种情况请把报错贴给我。

## 4. 时间估计（按 200 轮的实测时长线性推算，属于推断）

| 运行 | 估计 |
|---|---|
| A4 l，batch 6 | 约 7 小时 |
| A4 l，batch 3 | 约 7 小时 |
| A3 n，batch 6 | 约 2.6 小时 |
| A3 n，batch 3 | 约 3 小时 |

合计约 20 小时。显存：l 在 batch 6 下估计约 18 GiB。

## 5. 结果怎么判断

以 last 的 mAP50-95 为主，best 并列看。单种子的波动参考 l 的三种子标准差，约 1 个点。所以差距不到 1 个点的，不下结论。

| 比较 | 说明什么 |
|---|---|
| A4_b6 对 A4_b3 | BN（batch）对 l 的影响。高出 2 个点以上，就说明是 BN 的问题 |
| A3_b6 对 A3_b3 | n 是否也受 batch 影响，用来交叉验证 |
| A4_b6 对 A3_b6 | 同等条件下 l 能否超过 n，这是最终要回答的问题 |
| 300 轮对已有 200 轮（A4_b3 对 A4_s42，A3_b6 对 A3_s42） | 训练轮数不够的影响 |

结果出来后，把 4 个目录里的 `results.csv`、`comparison_run.json`、`eval/*_metrics.json` 传上来，我来解读，并检查最后 20 轮有没有收敛。
