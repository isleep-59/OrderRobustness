# CSE5025 课程项目核心实验图表汇总

> **实验配置**：模型 `DeiT-T/16`（输入 $224\times 224$，默认 $14\times 14 \Rightarrow N=196$ 个 Patch），`ImageNet-1K` 验证集抽取 100 张类别不重复的原图预测正确样本（`seed=42`），单图严格限制前向推理评估预算 **$Q = 2000$ 次**。  
> 完整数值大表、消融表及 Wilcoxon 配对显著性检验见同目录 **[tables.md](./tables.md)**。

---

## 1. 允许移动块数 $K=0 \to 32$ 的分类准确率衰减对比（动机与算法威力总览）

- **看点**：普通随机打乱 $K$ 个块（黑点线）即使动到 32 块，准确率仍高达 **88% ~ 99%**；把搜出的 $K$ 个块直接涂灰遮掉（灰虚线）准确率也在 **70%** 左右；而 **模拟退火（SA）** 与 **稀疏混合遗传算法（Sparse Memetic GA）** 搜索出的最坏排列使模型准确率从 **100% 断崖暴跌至 38% ($K=16$) 直至 14% ($K=32$)**。

![K-Sweep Accuracy Decay](./fig4_k_sweep.png)

---

## 2. 实验一（Problem A, $K=16$）：100 张图收敛过程与累计攻破率

- **PPT 精简 4 线版**（保留 `Budgeted Random`、`PMX Repair GA`、`SA`、`Sparse Memetic GA`；书面报告用 6 线完整版见 `fig1_convergence_problem_a.png`）：
- **看点**：左图中水平虚线 `y = 0` 为分类翻错分界线（`> 0` 即误分）。`Sparse Memetic GA` 前 500 次查询快速爆发越过 `0` 线，且依靠 GPU 种群批处理**单图仅需 1.46 秒（比单步串行的 SA 快 11 倍）**；`SA` 前期高温探路、后期低温精细收口，在 2000 次终点达到最高平均分差 `+1.443`（攻破率 `68%` vs `Memetic GA` `67%`）。

![Problem A Convergence (PPT 4-Line)](./ppt_fig1_convergence_problem_a.png)

---

## 3. 实验一（Problem B）：逆转分类所需的最少移动块数 $k^*$ 累积分布

- **PPT 精简 4 线版**（6 线完整版见 `fig2_kstar_cdf_problem_b.png`）：
- **看点**：纵轴表示“最多只动 $k$ 个块就能搞错的图片百分比”。两条新方法**仅互换 1 对块（$k=2$）就能攻破 21% 的干净样本**，$k \le 6$ 攻破 **42%**（`SA` 中位数 $k^*=10$，`Memetic GA` 中位数 $k^*=11$）；传统 `PMX Repair GA` 因交叉破坏稀疏结构，中位数高达 $k^*=96$。

![Problem B k* CDF (PPT 4-Line)](./ppt_fig2_kstar_cdf_problem_b.png)

---

## 4. 实验二：网格规模可扩展性（$N = 49 \to 196 \to 784$，50 张图，$K=16$）

- **PPT 精简 4 线版**（6 线完整版见 `fig3_scalability.png`）：
- **看点**：当切块加密 16 倍至 $28\times 28$（$N=784$，可行空间暴涨至 $6.43\times 10^{45}$）时，**`Sparse Memetic GA` 攻破率升至 `74.0%` 反超 `SA`（`68.0%`）**，同时单图耗时稳定在 **~1.0–1.2 秒**（始终比 `SA` 的 ~10.5 秒快近 **10 倍**）。

![Scalability Across Grid Sizes (PPT 4-Line)](./ppt_fig3_scalability.png)

---

## 5. 实验三：真实 ImageNet 样本四联诊断案例（`cases/`）

每张图从左到右依次为：**(a) 原图** $\to$ **(b) 随机移动同数量块** $\to$ **(c) 把搜出的关键块直接涂灰遮挡** $\to$ **(d) 算法搜出的最坏块交换**。

1. **跨栏边牧（仅对调 1 对块 $k^*=2$，99% 画面未动）**：
   ![Border Collie k=2](./cases/case_14_s0011605_k2.png)
2. **钓鱼竿误分为步枪（`Sparse Memetic GA` 搜出，仅对调 1 对块 $k^*=2$）**：
   ![Reel to Rifle k=2](./cases/case_4_s0037918_k2.png)
3. **吹口琴 90.7% 高置信度崩溃（仅对调 2 对块 $k^*=4$）**：
   ![Harmonica k=4](./cases/case_23_s0029665_k4.png)
4. **脱粒机翻错（`SA` 搜出，仅对调 2 对块 $k^*=4$）**：
   ![Thresher k=4](./cases/case_28_s0042830_k4.png)
