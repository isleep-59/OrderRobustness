# OrderRobustness：图像块置换鲁棒性审计

这个项目从模型原本识别正确的图片出发，保持所有图像块的像素内容不变，只改变少量块的位置，检查预测是否会翻转。它测量的是给定搜索预算下发现的弱点；搜索没有找到攻击，不等于已经证明模型鲁棒。

## CSE5025 组合优化课程项目快速复现（同 NAS 服务器开箱即用）

组员在挂载了 `/data/nas-hdd` 的实验室服务器上 `git clone` 后，无需额外拷贝数据集（清单 `datasets/manifests/course_deit_tiny_clean_100.json` 已指向全员可读的 NAS ImageNet-1K 验证集路径）：

```bash
pip install -r requirements.txt
pytest tests/ -q

MANIFEST=datasets/manifests/course_deit_tiny_clean_100.json
OUT=./outputs/course_repro

# 1. 快速冒烟验证（前 5 张图跑通 6 个求解器的 Problem A K=16 与 Problem B）
python experiments/course_project_benchmark.py \
  --manifest "$MANIFEST" --max-samples 5 --stage main --K 16 --Q 2000 \
  --device cuda:0 --output-dir "$OUT/smoke5" --resume

# 2. 完整 100 张图主实验（Problem A K=16 + Problem B + 主方法多随机种子）
python experiments/course_project_benchmark.py \
  --manifest "$MANIFEST" --max-samples 100 --stage main --K 16 --Q 2000 \
  --extra-seeds 43 44 --device cuda:0 --output-dir "$OUT/main100" --resume

# 3. 50 张图多网格可扩展性（N = 49, 196, 784）与 K=0..32 半径扫描
python experiments/course_project_benchmark.py \
  --manifest "$MANIFEST" --max-samples 50 --stage scalability \
  --patch-sizes 32 16 8 --K 16 --Q 2000 --device cuda:0 --output-dir "$OUT/scale50" --resume

python experiments/course_project_benchmark.py \
  --manifest "$MANIFEST" --max-samples 50 --stage k_sweep \
  --radii 0 2 4 8 12 16 24 32 --Q 2000 --device cuda:0 --output-dir "$OUT/ksweep50" --resume

# 4. 一键汇总统计检验表格、报告 6 线图、PPT 精简 4 线图及四联真图案例
python experiments/course_project_plots.py \
  --record-dirs "$OUT/main100" "$OUT/scale50" "$OUT/ksweep50" \
  --K 16 --seed 42 --render-cases 6 --device cuda:0 --output-dir "$OUT/plots"
```

- 已有跑完定稿的图表与统计大表可直接查看 [`slides/exp_results/README.md`](slides/exp_results/README.md) 与 [`slides/exp_results/tables.md`](slides/exp_results/tables.md)。
- 第一位主讲交互动画幻灯片位于 [`slides/part1_slides/index.html`](slides/part1_slides/index.html)（浏览器直接打开即可）。

- **Problem A**：给定错位块数上限 `K`，在最多 `Q` 次搜索前向内最大化“其他类别最大 logit − 真值 logit”。
- **Problem B**：在整个可动区域内搜索尽量小的成功错位数 `k*`，不使用 Problem A 的 `K` 上限。没有找到攻击时保存 `null`，统计时作为 `+inf`，保留在完整分母里。
- **区域**：`global` 全图；`background_only` 锁住全部前景；`object_only` 只移动前景。

`K` 是错位位置数，不是交换操作次数。两块互换的 Hamming 距离是 2；不存在恰好错位 1 块的排列。`perm[i]` 表示目标位置 `i` 接收原图的哪一块。

## 目录与旧项目的对应关系

```text
OrderRobustness/
├── configs/                       # DeiT Tiny / Small / Base YAML
├── src/
│   ├── data/                      # 标签、切块、BBox 投影
│   ├── models/                    # 模型评估、查询计费、Token Drop
│   ├── solvers/                   # Random / SA / PMX / Sparse GA / Memetic GA
│   ├── analysis/                  # 对照、迁移、统计、四联图
│   └── utils/                     # 随机种子、设备、JSONL
├── experiments/
│   ├── common.py                  # 参数、断点、几何与汇总共用逻辑
│   ├── build_clean_manifest.py
│   ├── exp0_smoke_gate.py
│   ├── exp1_k_sweep_and_controls.py
│   ├── exp2_subspace_locking.py
│   ├── exp3_solver_benchmark.py
│   └── exp5_transfer_and_anatomy.py
├── tests/
├── run.py
├── datasets/                      # 已有数据链接，仅作为输入
├── results                        # 已有 NAS 输出链接
└── project_story_and_experiment_spec.md
```

| CorrectivePermutation 中的用法 | 本项目的对应实现 |
| --- | --- |
| `run.py` 的 config、single/dataset、模型和设备参数 | 保留这些入口，增加 manifest、A/B、K/Q、区域与断点参数 |
| 从识别错误的图片搜索纠正排列 | 默认仅审计识别正确的图片，搜索使预测变错的排列 |
| `src/ga/optimizer.py` 的传统 GA | `src/solvers/` 统一接口，支持五种同预算求解器 |
| 按 ViT / ResNet 分开的 evaluator | `ModelEvaluator` 使用 timm，共用 logits 与 margin 接口 |
| 图像切块与结果目录 | `PatchManager` 保留像素；JSONL、`.npy` 与 PNG 分开存储 |

两个仓库独立运行。本项目不修改 `CorrectivePermutation` 的程序或数据。

## 环境与离线测试

下面命令在仓库根目录执行。已有环境可直接使用：

```bash
PY=/home/shijie/miniconda3/envs/cp/bin/python
/home/shijie/miniconda3/envs/cp/bin/pytest tests/ -v
$PY -m compileall -q src experiments tests run.py
$PY run.py --help
```

依赖见 `requirements.txt`。测试通过 `tmp_path` 创建图片、XML 和输出，禁止网络连接；不会读取真实 ImageNet 图片，不会向仓库的 `datasets/` 或 `results/` 写入测试数据。测试使用随机初始化的小型 timm ViT，不下载模型权重。

实际实验默认 `pretrained: true`，需要预训练权重或可用缓存。`--no-pretrained` 可检查程序运行，但随机初始化模型的结果不能作为预训练模型实验结论。

## 配置与单次运行

`configs/base_deit_tiny.yaml` 给出完整默认值。`deit_small.yaml` 和 `deit_base.yaml` 用 `extends` 继承同目录下的基础配置。优先级为：默认值 < YAML < 程序传入的 config < CLI。YAML 的 `extends` 相对配置文件解析；数据与输出相对当前工作目录解析。

```bash
PY=/home/shijie/miniconda3/envs/cp/bin/python
DATA=./datasets/imagenet/imagenet_1k/val
OUT=./outputs

# 没有 BBox 也可以先构建全图实验的公共干净样本。
$PY experiments/build_clean_manifest.py \
  --dataset-path "$DATA" --models deit_tiny_patch16_224 \
  --num-samples 50 --seed 42 --device cuda:0 \
  --output "$OUT/manifests/pilot_global.json"

# 将下面路径替换为实际单图路径；ImageFolder synset 可自动推断标签。
$PY run.py --config configs/base_deit_tiny.yaml --mode single \
  --image-path "$DATA/n01440764/ILSVRC2012_val_00000293.JPEG" --true-label 0 \
  --solver sparse_memetic_ga --problem A --K 8 --Q 2000 \
  --device cuda:0 --output-dir "$OUT/single" --save-perms --save-vis

$PY run.py --config configs/base_deit_tiny.yaml --mode manifest \
  --manifest "$OUT/manifests/pilot_global.json" --max-samples 50 \
  --problem A --K 8 --Q 2000 --device cuda:0 \
  --output-dir "$OUT/audit" --save-perms

# 也可以直接扫描 ImageFolder；默认记录并跳过 clean-misclassified 样本。
$PY run.py --mode dataset --dataset-path "$DATA" --max-samples 10 \
  --problem B --solver sa --Q 2000 --output-dir "$OUT/dataset" --save-perms

# 完整重复原命令并增加 --resume，按实验键跳过已经完成的记录。
$PY run.py --config configs/base_deit_tiny.yaml --mode manifest \
  --manifest "$OUT/manifests/pilot_global.json" --max-samples 50 \
  --problem A --K 8 --Q 2000 --device cuda:0 \
  --output-dir "$OUT/audit" --save-perms --resume
```

`--include-misclassified` 显式允许审计原本错误的样本；这时可能出现 `k*=0`。`--use-cache` 开启置换去重，同组算法比较应保持一致。所有脚本都有 `--device`、`--seed`、`--max-samples` 和 `--resume`。

未指定输出路径时会使用 `./results`。上面的命令显式使用 `./outputs`，避免混入已有 NAS 结果。已经存在的非空输出要求 `--resume`，否则报错。每张图/每种配置单独落盘；改动预算、半径、种子或网格会形成新的记录键。输出、可视化选项不改变科学实验键；需补导出原来未保存的图或排列时，请用新的输出目录重新运行。

## Manifest 与 BBox

```bash
# BBOX 必须是直接包含 <image_stem>.xml 的目录。
BBOX=./datasets/bboxes
$PY experiments/build_clean_manifest.py \
  --dataset-path "$DATA" --bbox-dir "$BBOX" \
  --models deit_tiny_patch16_224 deit_small_patch16_224 deit_base_patch16_224 \
  --num-samples 200 --min-fg-ratio 0.20 --seed 42 --device cuda:0 \
  --output "$OUT/manifests/common_bbox.json"
```

程序按种子打乱每类候选，轮流从各类接收一张符合条件的图片，直到满足数量或候选用尽。所有列出的模型都必须识别正确。`--max-samples` 在构建阶段限制检查的候选数；在审计脚本中限制 manifest 的图片数。实际不足请求数量时，meta 同时保存请求数、实际数与检查数。

指定 BBox 目录后，缺失 XML 或面积不够的样本不进入清单。XML 按评估使用的 Resize + CenterCrop 投影，与框的并集交叠面积达到 25% 的 patch 算前景。保存原始 XML 路径和投影框，换网格时重新计算。只有前景索引而没有 XML/投影框的旧清单，不能直接把索引用到另一种网格；不匹配时前景标为不可用，受限区域运行会报错。

`size_bucket` 为 small（<20%）、medium（20%–50%）、large（>50%）。默认面积门槛会排除 small；需要该切片时设置 `--min-fg-ratio 0`。省略 BBox 目录会得到 `bbox_available: false`、`fg_indices: null`、`bbox_patch_ratio: null` 的有效全图清单。

## 实验 0–5

大规模运行前，先用固定 K/Q 和代表性图片比较 `--eval-batch-size`（如 16/32/64）及 `--use-compile`。记录编译预热后的吞吐、GPU/CPU 利用率、峰值显存和全任务 ETA；确认加速路径实际运行，并给其他任务留资源。不要为了提速改动 K、Q、样本集合或算法设置。若测得耗时不可接受，应先决定下一步再启动长任务。以下是实验命令示例，不会自动串行启动所有阶段。

```bash
MANIFEST="$OUT/manifests/common_bbox.json"

# 0：先看五线对照、Problem B 分布和最多 3 张四联图，再决定是否扩展。
$PY experiments/exp0_smoke_gate.py --manifest "$MANIFEST" \
  --max-samples 50 --K 8 --Q 2000 --model deit_tiny_patch16_224 \
  --device cuda:0 --seed 42 --num-vis 3 --output-dir "$OUT/exp0"

# 1：绝对预算五线曲线，以及相对于物体大小的预算。
$PY experiments/exp1_k_sweep_and_controls.py --manifest "$MANIFEST" \
  --models deit_tiny_patch16_224 deit_small_patch16_224 deit_base_patch16_224 \
  --radii 0 2 4 6 8 12 16 24 32 --rel-rhos 0.05 0.10 0.15 0.20 \
  --Q 2000 --device cuda:0 --seed 42 --output-dir "$OUT/exp1"

# 2：前景占比门禁内的三个子空间。
$PY experiments/exp2_subspace_locking.py --manifest "$MANIFEST" \
  --radii 4 8 16 --min-fg-ratio 0.20 --max-fg-ratio 0.70 \
  --Q 2000 --device cuda:0 --output-dir "$OUT/exp2"

# 3：完整笛卡尔积：求解器 × 预算 × 网格，A 各半径与 B 各运行一次。
# 默认组合很多；可先用少量图片、单预算和单网格验证运行成本。
$PY experiments/exp3_solver_benchmark.py --manifest "$MANIFEST" \
  --solvers budgeted_random sa pmx_repair sparse_ga sparse_memetic_ga \
  --radii 6 8 12 --budgets 500 1000 2000 5000 --patch-sizes 32 16 8 \
  --device cuda:0 --seed 42 --output-dir "$OUT/exp3"

# 4：复用实验 1 的 --models 扫描模型，无需另一份搜索实现。
# 非 DeiT 模型也走 timm；不兼容的 Token Drop 会记录为 null。
$PY experiments/exp1_k_sweep_and_controls.py --manifest "$MANIFEST" \
  --models deit_tiny_patch16_224 resnet18 --radii 0 2 4 8 16 \
  --Q 2000 --device cuda:0 --output-dir "$OUT/exp4_curves"
# 若需要这些模型的 k* CDF，分别以 --model 运行实验 3 的 Problem B 部分。

# 5：只读取已有搜索结果，不重新搜索；输入记录引用相对目录内的 .npy。
$PY experiments/exp5_transfer_and_anatomy.py \
  --source-records "$OUT/exp1/records.jsonl" "$OUT/exp3/records.jsonl" \
  --target-models deit_tiny_patch16_224 deit_small_patch16_224 deit_base_patch16_224 \
  --paired-trials 10 --num-vis 3 --device cuda:0 --output-dir "$OUT/exp5"
```

比较多个架构时，应先用同一组 `--models` 重建公共干净清单。实验 5 支持 `--source-dir` 简写、`--perm-dir` 重定位排列文件和 `--manifest` 补充旧记录的样本信息；`.npy` 必须有对应记录，才能知道图片、标签、来源模型与可动区域。

## 输出与统计约定

- `records.jsonl`：每个实验组合一行，含规格 §6.2 要求的字段、种子、状态、实际网格、收敛轨迹和排列路径。`nfe_used` 只计搜索前向，clean、Mask/Drop、随机对照独立记录或汇总。`wall_time_sec` 沿用核心计时，包含 clean 和搜索，不含事后对照/作图。
- `perms/*.npy`：完整 gather 排列；保存先于完成记录，断点不会将未保存的排列误认为完成。
- `summary.json`：按模型、算法、预算、区域、网格、种子等分组。`k*` 的 CDF、删失率和分位数保留未攻破样本；`uncensored_mean` 明确只针对成功子集。
- `visualizations/*.png`：原图、同实际错位数随机排列、同位点遮挡、搜索排列。图中标注真实预测和概率，不预设哪张图应该正确。

分位数采用经验 CDF 的最近秩定义；分位点落在 `+inf` 时写 `null`。Problem B 的 Wilcoxon 只对两算法都观察到有限 `k*` 的配对样本计算，明确列出排除的删失对数；它不能代替完整分母的 CDF 比较。

五线汇总同时给出 `total_samples`、对照可用/不可用数、完整分母准确率和可用子集准确率。Token Drop 不支持、物体块不足 K，或精确随机半径为 1 时，对照为 `null`。只要有对照不可用，该组完整准确率也为 `null`，另报完整分母下的已知正确比例（下界）和可能准确率上界，避免把缺测当成错误。`conditional_recovery_rate` 是搜索已攻破子集中的对照正确率；有缺测时同样为 `null`，可用子集结果单独标为 `available_conditional_recovery_rate`。随机基线每图默认 5 次取均值，不挑最好结果；Same-K 对照使用搜索结果实际错位数，可能小于 K。

迁移时的概率下降定义为 `p_true(clean) - p_true(perturbed)`。目标模型 clean 正确的样本用于迁移攻击率与配对检验，同时报告全部样本数和 clean 错误数。Top-10% 重要块来自逐块遮挡引起的真值 logit 下降；这些前向不是搜索，但仍有实际推理成本。

## 程序调用

所有入口使用 `main(argv=None, *, evaluator=None, config=None)`，不会在 import 时启动实验。`evaluator` 可以是已有 `ModelEvaluator`，多模型任务也可以传 `{模型名: evaluator}`；省去重新构造模型和下载。未显式指定图像/块尺寸时使用注入 evaluator 的尺寸。

```python
import run
summary = run.main(
    ["--mode", "manifest", "--manifest", "/path/to/manifest.json",
     "--output-dir", "/path/to/output", "--K", "2", "--Q", "8"],
    evaluator=my_evaluator,
    config={"pretrained": False, "seed": 42},
)
```
