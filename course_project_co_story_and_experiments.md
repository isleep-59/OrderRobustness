# CSE5025 组合优化课程项目方案：故事线重构、数学建模与极简补实验指南

> **对应课程要求**：[Presentation Requirement.pdf](./slides/Presentation%20Requirement.pdf)（英文技术报告 10+2 分 + 7 分钟不超 10 页 PPT 答辩 10 分）  
> **核心定位**：剥离冗长的深度学习可解释性铺垫，将原有探索性工作重构为一个**目标明确、边界清晰、算法与问题结构深度咬合的大规模有界离散置换组合优化问题（Bounded Discrete Permutation Optimization）**。

---

## 1. 为什么要换讲法：从“无终点的可行解搜索”到“严格的组合优化”

### 1.1 原论文故事在组合优化课上的两个痛点
在原有手稿（[25076_Probing_Compositional_Fa.pdf](./25076_Probing_Compositional_Fa.pdf)）中，问题定义为：对模型**预测错误**的图像，寻找**任意一个**块排列 $\pi \in S_N$ 使预测变回真值标签 $y_{\text{true}}$，一旦翻对立即早停。放到组合优化课程答辩（仅 **7 分钟汇报**）中有两个致命短板：
1. **数学本质是“满足性搜索（Feasibility Search）”而非“最优化（Optimization）”**：打乱 180 个块成马赛克翻对，与只对调 2 个块翻对，在原目标下都算“成功”。没有唯一或有下界的最优目标值，就无法定义**解的质量（Solution Quality / Gap）**，也无法证明一种优化算法比另一种搜出的解“更优”。
2. **背景解释成本太高**：要花三四分钟解释“为什么把错图打碎反而分对了”“测试时哪来的真值标签”，真正重要的**数学建模、复杂度与启发式算子设计**反而被边缘化。

### 1.2 两句话讲清重构后的组合优化问题（开场 20 秒立住故事）

通过引入**置换 Hamming 距离 $d_H(\pi, \pi_{\text{orig}})$（被移动的图像块数量）**作为硬预算或优化目标，并改在**原本预测正确的干净图像**上评估最坏情况空间鲁棒性，整个问题两句话就能让全班秒懂：

- **中文版（答辩口播）**：
  > 1. **直观场景**：把一张视觉模型原本高置信度识别正确的图片切成 $N=196$ 个拼图块，如果**不修改任何像素内容、最多只允许调换其中 $K$ 个块的位置**（如仅动 $8$ 个块，95% 以上画面原封不动），模型的识别会不会彻底崩溃？
  > 2. **组合优化问题**：在规模高达 $N!$ 且完全不可微的离散置换空间 $S_N$ 中，在固定模型查询预算 $Q$ 内，**如何搜索移动不超过 $K$ 个块的最坏排列以最大化分类误差（固定预算最大化问题），或寻找推翻模型预测所需的最少移动块数 $k^*$（最小扰动代价问题）？**

- **英文版（可直接用于英文 Technical Report 摘要/引言）**：
  > *Given a clean image partitioned into $N$ non-overlapping patches, existing spatial robustness evaluations rely solely on random patch shuffling (average-case), leaving worst-case structural vulnerability unexplored. We formulate worst-case spatial robustness auditing as a **cardinality-constrained black-box permutation optimization problem** over the symmetric group $S_N$: within a strict query budget $Q$, find a bounded permutation moving at most $K \ll N$ patches to maximize classification margin loss (or find the minimum number of displaced patches $k^*$ required to flip the prediction).*

*(备选说明：若想 100% 沿用原论文在“错分图像”上的设定，同样只需加上距离目标——**“最少移动多少个图像块（$\min d_H(\pi,\pi_{\text{orig}})$）能让错分图像恢复正确预测”**，数学模型与下面的求解器 100% 通用；但“攻破正确样本”无需解释真值标签来源，答辩抗追问能力更强，推荐优先采用。)*

---

## 2. 紧扣课程评分标准的五大核心模块内容设计

[Presentation Requirement.pdf](./slides/Presentation%20Requirement.pdf) 第 2 页要求技术报告与 PPT 必须涵盖以下 5 个核心部分：

### 2.1 问题背景（Problem Background）
- **应用领域**：可信 AI 与视觉基础模型（Vision Transformer / CNN）的空间结构鲁棒性审计（AI Safety & Model Auditing）。
- **现实痛点**：
  - 在像素级扰动中，学界早已知道“抗随机高斯噪声 $\neq$ 抗最坏情况对抗攻击（PGD）”；
  - 但在**离散图像块位置/顺序扰动**中，现有工作（如 Naseer et al., NeurIPS 2021）仅凭**随机打乱（Random Shuffling）**不掉点就断言模型空间结构鲁棒。要测出真实的**最坏情况鲁棒下界**，必须求解离散置换空间上的组合最优化问题。

### 2.2 数学建模（Mathematical Modeling）

给定图像 $I$ 划分为 $N = g \times g$ 个不重叠网格块（标准 $14\times 14 \Rightarrow N=196$），原顺序记为恒等排列 $\pi_{\text{orig}} = (1, 2, \dots, N)$。对任意初始预测正确的样本（$\arg\max_c f(I)_c = y_{\text{true}}$），定义无目标 **C&W Margin Loss**：
$$\mathcal{L}(\pi) = \max_{c \neq y_{\text{true}}} f(P_\pi)_c - f(P_\pi)_{y_{\text{true}}}$$
当且仅当 $\mathcal{L}(\pi) > 0$ 时，模型预测发生错误翻转。

#### 形式一：0-1 置换矩阵整数规划模型（Permutation Matrix IP Formulation，彰显课程科班功底）
引入二元决策变量 $X = [x_{ij}] \in \{0, 1\}^{N \times N}$，其中 $x_{ij} = 1$ 表示将原图第 $j$ 号块放置到网格位置 $i$（对角元 $x_{ii} = 1$ 表示位置 $i$ 未发生变动）：

- **Problem A（固定距离预算 $K$ 的最坏损失最大化）**：
  $$\begin{aligned}
  \max_{X \in \{0,1\}^{N \times N}} \quad & \mathcal{L}\big(f(X \cdot P_{\text{orig}})\big) \\
  \text{s.t.} \quad & \sum_{j=1}^N x_{ij} = 1, \quad \forall i \in \{1, \dots, N\} \quad (\text{每个槽位恰好放一块}) \\
  & \sum_{i=1}^N x_{ij} = 1, \quad \forall j \in \{1, \dots, N\} \quad (\text{每块恰好出现一次}) \\
  & N - \sum_{i=1}^N x_{ii} \le K \quad (\text{Hamming 错位块数预算约束})
  \end{aligned}$$

- **Problem B（最小翻转扰动半径 $k^*$ 求解）**：
  $$\begin{aligned}
  k^*(I) = \min_{X \in \{0,1\}^{N \times N}} \quad & N - \sum_{i=1}^N x_{ii} \\
  \text{s.t.} \quad & \sum_{j=1}^N x_{ij} = 1, \;\forall i; \quad \sum_{i=1}^N x_{ij} = 1, \;\forall j \\
  & \mathcal{L}\big(f(X \cdot P_{\text{orig}})\big) > 0
  \end{aligned}$$
  *（注：双射置换不可能只错位 1 个元素，故非平凡可行解天然具有严格整数下界 $k^*(I) \in \{2, 3, \dots, N\}$。）*

#### 形式二：对称群稀疏轮换分解表示（支撑算法算子设计）
任意置换 $\pi \in S_N$ 可唯一分解为若干**顶点互不相交的非平凡轮换（Disjoint Cycles）** $C_1, \dots, C_m$（每个 $|C_r| \ge 2$），且错位总数严格等于各轮换长度之和：
$$d_H(\pi, \pi_{\text{orig}}) = \sum_{i=1}^N \mathbb{I}[\pi(i) \neq i] = \sum_{r=1}^m |C_r| \le K.$$
当 $K \ll N$（如 $N=196, K=8$）时，任何可行解本质上只是恒等排列上叠加了 **$1 \sim 4$ 个短环（例如最多 4 对 2-swap）**——这一稀疏代数结构是后续算法设计的核心抓手。

### 2.3 复杂度分析（Complexity Analysis）

1. **可行域规模的组合爆炸**：
   记 $D_k = k! \sum_{j=0}^k \frac{(-1)^j}{j!} \approx \frac{k!}{e}$ 为 $k$ 个元素的错排数（Derangements），有界 Hamming 球 $\mathcal{B}_K = \{\pi \in S_N : d_H(\pi, \pi_{\text{orig}}) \le K\}$ 的精确基数为：
   $$|\mathcal{B}_K| = \sum_{k=0}^{K} \binom{N}{k} D_k.$$

   | 网格规模 $g \times g$ | 块数 $N$ | 全排列空间 $N!$ | $|\mathcal{B}_4|$ ($K=4$) | $|\mathcal{B}_8|$ ($K=8$) | $|\mathcal{B}_{16}|$ ($K=16$) |
   |---|---|---|---|---|---|
   | $7 \times 7$ | $49$ | $\approx 6.1 \times 10^{62}$ | $1.95 \times 10^6$ | $6.85 \times 10^{12}$ | $2.66 \times 10^{25}$ |
   | $14 \times 14$（标准 ViT） | $196$ | $\approx 5.1 \times 10^{365}$ | $5.39 \times 10^8$ | **$6.97 \times 10^{17}$** | $9.35 \times 10^{35}$ |
   | $28 \times 28$ | $784$ | $\approx 3.0 \times 10^{1930}$ | $1.41 \times 10^{11}$ | $5.07 \times 10^{22}$ | $6.43 \times 10^{45}$ |

   即便只允许在 $196$ 个块中动 $K=8$ 个块，可行解空间已高达 **$6.97 \times 10^{17}$**，暴力枚举完全不可行。

2. **强 NP-hard 归约证明思路（答辩 Q&A 杀手锏）**：
   - 考虑该问题的一个极简特例：仅保留单层自注意力（Self-Attention）中块内容特征与位置编码的二阶成对交互项，目标函数退化为关于置换矩阵 $X$ 的二次型 $F(X) = \sum_{i,j=1}^N \sum_{u,v=1}^N A_{uv} B_{ij} x_{iu} x_{jv} = \text{tr}(A X^\top B X)$。
   - 当 $K = N$ 时，该特例与经典的 **二次指派问题（Quadratic Assignment Problem, QAP）** 精确等价（对任意 $m \le K$ 的 QAP 实例，亦可通过填充 $N-m$ 个零收益固定块在 $O(N^2)$ 多项式时间内归约到有界半径问题 $\mathcal{B}_K$）。
   - 由于 QAP 是著名的**强 NP-hard 问题**（Sahni & Gonzalez, 1976，甚至不存在多项式时间常数近似算法），而多层非线性深度网络目标严格泛化了上述二次型，因此本问题的判定与优化版本均为 **NP-hard**。此外，每次评估需调用一次神经网络前向推理，计算上还受到严苛的**前向推理评估预算 $Q$** 限制。

### 2.4 设计理念（Design Rationale：为什么选元启发式？为什么要改造算子？）

| 候选方法范式 | 能否用于本问题？ | 根本原因分析（Design Rationale） |
|---|---|---|
| **精确整数规划（MILP / Gurobi）** | ❌ 不可行 | 约束虽是漂亮的双随机线性指派约束，但目标函数 $\mathcal{L}(f(X\cdot P_{\text{orig}}))$ 包含 12 层 Self-Attention/GELU 等高度非线性非凸运算，即便已知全部参数也无法写成紧凑的线性或凸二次表达式。 |
| **动态规划（DP）** | ❌ 不可行 | 全局注意力机制使任意两个块的位置分配高度耦合，破坏了无后效性与最优子结构，子集状态空间呈 $O(2^N)$ 指数爆炸。 |
| **梯度下降 / 连续松弛（PGD / Sinkhorn）** | ❌ 离散不可导/失真 | 尽管模型本身是白盒（参数全部可访问），但整块替换是离散 $\{0,1\}$ 行为，对离散置换本身无法做连续梯度更新；若强行松弛为双随机软矩阵，前向传播看到的是“多块像素线性叠加的模糊重影”，投影回离散置换时效果剧烈崩塌。 |
| **传统排列遗传算法（`PMX` GA）** | ⚠️ 结构失配 | 传统 `PMX` 交叉专为 TSP 等**全排列问题**设计，两父代一交叉就会大面积破坏不动点（产生 $d_H \gg K$ 的非法解），后续被迫引入随机修复（Repair），极易把好不容易搜到的敏感块交换直接抹除。 |
| **结构感知局部搜索 / SA / 稀疏轮换 Memetic GA（本文方案）** | ✅ **最优匹配** | 充分利用 $K \ll N$ 时可行解的**稀疏不相交轮换结构（Sparse Disjoint Cycles）**：所有邻域移动与交叉算子直接在稀疏轮换空间操作，**100% 天然保界（无需破坏性修复）**，兼具全局组合探索与局部精细剪枝能力。 |

### 2.5 求解方法设计（Method Design）

所有求解器统一运行在严格公平的**前向推理预算控制器**下：**1 Query = 1 张重排图像的 1 次模型前向推理**，每张图总预算上限固定为 $Q$（默认 $Q = 2000$，支持 GPU Batch 并行评估）。

1. **基线 1：`Budgeted Random Search`（预算受限随机搜索）**
   - 在可行球 $\mathcal{B}_K$ 内独立均匀采样 $Q$ 个满足 $d_H(\pi, \pi_{\text{orig}}) \le K$ 的随机错排，返回目标值最优的解。用于量化“纯靠运气采样”的基准水平。

2. **基线 2：`Greedy / First-Improvement Local Search (Hill-Climbing)`（爬山局部搜索）**
   - 从 $\pi_{\text{orig}}$（或小半径随机起点）出发，每步在**保界稀疏邻域 $\mathcal{N}_K(\pi)$** 内采样候选移动（批量评估一个 mini-batch 邻域解），**仅当目标函数严格提升时接受移动**；若连续若干步停滞则随机重启，直至耗尽预算 $Q$。
   - **保界稀疏邻域三算子**（保证任意一步后严格满足 $\pi' \in \mathcal{B}_K$）：
     - *Add-Swap*（当 $d_H \le K-2$）：从未动块集合中选两块 $u, v$ 对调（$d_H$ 增加 $2$）；
     - *Replace-Target*（当 $d_H \ge 2$）：选一个已错位块，还原其一端并改与一个新的未动块配对（保持 $d_H \le K$）；
     - *Revert-Step*（当 $d_H \ge 2$）：选一个错位位置 $i$ 与 $\pi^{-1}(i)$ 交换，将其直接还原回原位（使 $d_H$ 减少 $1$ 或 $2$）。

3. **方法 3：`Simulated Annealing (SA)`（模拟退火算法）**
   - 同样采用上述**保界稀疏邻域三算子**生成候选解 $\pi' \in \mathcal{N}_K(\pi)$，几何降温调度 $T_t = T_0 \alpha^t$。
   - **Metropolis 准则**：若 $\Delta = J(\pi') - J(\pi) \ge 0$ 则必接受；否则以概率 $\exp(\Delta / T_t)$ 接受劣解，从而跳出爬山法易陷入的局部极值陷阱。
   - *在 Problem B 中的统一适应度设计*（所有算法通用）：采用**字典序适应度**——未攻破前（$\mathcal{L}(\pi) \le 0$）最大化 $\mathcal{L}(\pi)$；一旦攻破（$\mathcal{L}(\pi) > 0$），优先最小化错位块数 $d_H(\pi)$，同 $d_H$ 下取 $\mathcal{L}(\pi)$ 更大者。

4. **基线 4：`Standard GA (PMX + Feasibility Repair)`（传统排列遗传算法对照）**
   - 沿用原论文的 `PMX` 交叉 + `Swap` 变异 + 精英保留。
   - 由于 `PMX` 子代经常出现 $d_H(\pi) > K$，评估前执行随机修复：随机抽取错位位置 $i \in M(\pi)$ 与 $\pi^{-1}(i)$ 交换还原，循环直至 $d_H(\pi) \le K$。用于定量验证“无视稀疏球结构的算子 + 盲目修复”造成的性能损失。

5. **核心方法 5：`Sparse Memetic GA`（保界稀疏轮换交叉 + 局部精修混合演化算法）**
   - **Sparse Cycle Crossover（保界轮换交叉）**：将两父代 $\pi_A, \pi_B$ 分别分解为不相交非平凡轮换集合 $\mathcal{C}_A, \mathcal{C}_B$；将并集 $\mathcal{C}_A \cup \mathcal{C}_B$ 随机打乱后依次扫描，只要当前轮换与已选轮换**顶点互不相交**且总长度 $\sum |C| \le K$ 就选入子代。**100% 天然生成合法置换且严格落在 $\mathcal{B}_K$ 内，零修复损耗**，能把不同父代各自发现的脆弱块对无损拼接到一起。
   - **稀疏变异**：复用保界三算子（`Add-Swap` / `Replace-Target` / `Revert-Step`）。
   - **Memetic 局部搜索精修（Local Search Intensification，计入总预算 $Q$）**：
     - *Problem A（精英搭档强化）*：每隔若干代对当代最优个体的活跃错位块抽样测试一批替换搭档，择优贪心更新；
     - *Problem B（贪心回退剪枝 `Greedy Backward Pruning`）*：每当产生新的攻破个体（$\mathcal{L}(\pi) > 0$ 且 $d_H$ 更小），依次遍历其每个错位位置 $i \in M(\pi)$，测试将其还原（交换 $i$ 与 $\pi^{-1}(i)$）后是否仍满足 $\mathcal{L}(\pi') > 0$；若仍能翻转预测则永久还原，一键剔除冗余伴随交换，快速逼近极小半径 $k^*$。

---

## 3. 专为课程加分项定制的“最小补实验清单”

[Presentation Requirement.pdf](./slides/Presentation%20Requirement.pdf) 第 3 页明确：**最多可拿 2 个加分项（封顶 +2 分）**。下面的实验方案砍掉了一切繁琐的多架构与检测框依赖，**仅用 1 个主模型（`DeiT-T/16`）+ 100 张 ImageNet 验证集干净样本**（先用 20 张图跑 10 分钟冒烟测试确认曲线拉开，再跑满 100 张），单卡 GPU 约 **1~2 小时**即可全部跑完，同时稳踩 **加分项 1、加分项 2、加分项 4**！

### 3.0 统一实验基础配置
- **测试模型**：预训练 `DeiT-T/16`（输入 $224\times 224$，默认网格 $14\times 14 \Rightarrow N=196$）。
- **测试数据集**：从 ImageNet-1K 官方验证集中固定随机种子（如 `seed=42`）抽取 **100 张**原图预测正确的样本（每类最多 1 张，保证类别多样性）。
- **公平计费标准**：单图默认查询上限 **$Q = 2000$ 次前向推理**（严禁任何算法偷跑预算外的评估；所有局部剪枝消耗的评估全部计入 $Q$）。

---

### 实验一：五种求解器同预算基准对比（精准拿满【加分项 1：实证对比 + 统计分析】）

1. **实验设置**：
   - 在 100 张测试图上，固定 $N=196, Q=2000$，分别运行 5 种方法：`Random Search`、`Hill-Climbing LS`、`Simulated Annealing (SA)`、`PMX+Repair GA`、`Sparse Memetic GA`。
   - 同时测试两类优化目标：
     - **Problem A（固定预算 $K=8$ 最大化 $\mathcal{L}(\pi)$）**：记录每张图在 $Q=2000$ 步内的历史最大损失 $\mathcal{L}^*$、攻破率（Fooling Rate %，即 $\mathcal{L}^* > 0$ 的样本占比；等价于 $100\% - \text{Worst-Case Robust Acc@8}$），以及随查询步数 $q \in [1, 2000]$ 增长的平均最优目标值轨迹。
     - **Problem B（求解最小翻转块数 $k^*$，初始搜索上界可设 $K_{\max}=32$ 或不限）**：记录每张图找到的最小错位块数 $k^*(I)$（预算内未攻破记为右删失 $k^* = \infty$，**统计中位数与累积分布 CDF 时必须保留全部 100 张图做分母**）。
2. **需要产出的图表（直接放进报告与 PPT）**：
   - **表 1（主对比大表 + 统计显著性检验）**：

     | Solver | Problem A ($K=8$): Mean Max $\mathcal{L}$ ($\uparrow$) | Problem A ($K=8$): Fooling Rate % ($\uparrow$) | Problem B: Median $k^*$ (IQR) ($\downarrow$) | Problem B: $\% (k^* \le 6)$ ($\uparrow$) | Avg Time / Image (s) | Wilcoxon $p$-value (vs. Memetic GA) |
     |---|---|---|---|---|---|---|
     | `Random Search` | ... | ... | ... | ... | ... | ... |
     | `Hill-Climbing LS` | ... | ... | ... | ... | ... | ... |
     | `Simulated Annealing` | ... | ... | ... | ... | ... | ... |
     | `PMX + Repair GA` | ... | ... | ... | ... | ... | ... |
     | **`Sparse Memetic GA`** | **...** | **...** | **...** | **...** | ... | — |

     *(统计分析要求：在 100 张配对样本上对最优目标值 $\mathcal{L}^*$ 与 $k^*$ 做 **成对 Wilcoxon 符号秩检验**，以及主方法跑 3 个随机种子汇报 `Mean ± Std`，直接拿满加分项 1 的“适当统计分析”要求！)*
   - **图 1（收敛曲线图 Convergence Curve）**：横轴为查询次数 `Queries (0 → 2000)`，纵轴为 100 张图平均当前最优目标值 `Mean Best Margin Loss`（5 条曲线同屏对比，直观展示 `Sparse Memetic GA` 和 `SA` 如何甩开 `Random` 与 `PMX+Repair GA`）。
   - **图 2（最小翻转半径累积分布图 CDF of $k^*$）**：横轴为允许移动块数 $k \in [2, 32]$，纵轴为累计被攻破样本比例 $P(k^*(I) \le k)$，展示 `Greedy Backward Pruning` 如何把所需移动块数大幅压低到 $k^* \in [2, 6]$。

---

### 实验二：多维度性能与规模可扩展性分析（精准拿满【加分项 2：多维度性能分析】）

[Presentation Requirement.pdf](./slides/Presentation%20Requirement.pdf) 第 3 页明确点名评估维度包括：**解的质量、计算时间、可扩展性（Scalability）**。只需下面两个轻量切片实验：

1. **切片 2A —— 问题规模可扩展性（Scalability over Grid Size $N$）**：
   - 在同一批测试图（如取前 50 张子集以节省时间）上，保持输入分辨率 $224\times 224$ 与预算 $K=8, Q=2000$ 不变，改变切块网格粒度：
     - **小规模**：$7 \times 7$（块大小 $32\times 32$，**$N = 49$**，$|\mathcal{B}_8| \approx 6.9 \times 10^{12}$）
     - **中规模**：$14 \times 14$（块大小 $16\times 16$，**$N = 196$**，$|\mathcal{B}_8| \approx 7.0 \times 10^{17}$）
     - **大规模**：$28 \times 28$（块大小 $8\times 8$，**$N = 784$**，$|\mathcal{B}_8| \approx 5.1 \times 10^{22}$）
   - **产出图 3（Scalability 双联图）**：左图为 $N \in \{49, 196, 784\}$ 时各算法最终 `Mean Best Margin Loss / Fooling Rate` 柱状或折线图（展示当维度扩大 16 倍、搜索空间暴涨 $10^{10}$ 倍时，盲目搜索与 `PMX+Repair` 迅速退化，而结构感知算法保持高解质量）；右图为不同 $N$ 下的单图计算耗时（Wall-Clock Time）对比。

2. **切片 2B —— 扰动半径 $K$ 与查询预算 $Q$ 敏感度 + 算子消融**：
   - 扫描扰动半径 $K \in \{0, 2, 4, 8, 16, 32\}$：对比**平均情况随机打乱（`Average-Case Random-K`）**与**最坏情况组合搜索（`SA` / `Sparse Memetic GA`）**的模型准确率衰减曲线（展示随机打乱在 $K \le 16$ 时几乎不掉点，而优化搜索在 $K=4\sim 8$ 就令准确率断崖式下跌）。
   - 算子消融小表（验证 Design Rationale）：在 $N=196, K=8$ 下对比 ① `PMX + Repair GA`、② `Sparse Cycle GA (无局部精修)`、③ `Sparse Memetic GA (Cycle + Local Intensification/Pruning)`，定量证明“保界轮换交叉”和“局部精修”各自带来的净增益。

---

### 实验三：真实世界数据诊断可视化（精准覆盖【加分项 4：真实世界数据应用】）

- **零额外搜索开销**：直接从实验一 `Sparse Memetic GA` 攻破的 ImageNet-1K 真实样本中，挑出 2~3 张满足 $k^* \in \{2, 4, 6\}$ 的代表性图片，额外做 2 次前向推理（① 随机交换同样 $k^*$ 个块；② 将算法找出的那 $k^*$ 个块直接涂成均值灰块 `Same-k* Masking`）。
- **产出图 4（极具视觉冲击力的四联案例图）**：
  - `(a) Original Image`：高置信度预测正确（如 `Chickadee, 96.4%`）；
  - `(b) Random k*-Swap`：随机调换 $k^*$ 个块，依然高置信度预测正确；
  - `(c) Same-k* Patch Masked`：把搜出来的那 $k^*$ 个关键块直接遮挡抹掉，**依然预测正确**（一句话堵死评委质疑：“不是因为把目标物体遮没了，而是错位拼图触发了恶性的空间组合干扰！”）；
  - `(d) Optimized k*-Swap`：仅对调这 $k^*$ 个块（用醒目彩框标出对调位置，整张图人眼看依然完全清晰），模型预测彻底翻转崩溃！

---

## 4. 7 分钟（$\le 10$ 页 PPT）双人答辩分工与英文报告结构建议

### 4.1 答辩硬红线提醒
- **总时长 10 分钟 = 7 分钟汇报 + 3 分钟 Q&A（严禁超时！）**，平均每页 PPT 控制在 **40~45 秒**。
- **个人独立评分**：两人必须有清晰对等的分工，且各自都要熟悉整体内容以应对 Q&A。

### 4.2 推荐 10 页 PPT 逐页脚本与双人切分（每人约 3.5 分钟）

| 页码 | 标题（中英文皆可） | 核心呈现内容 | 负责成员与参考计时 |
|---|---|---|---|
| **Slide 1** | Title & Team Division | 题目、组员姓名学号、明确的模块分工表 | 成员 A（15s） |
| **Slide 2** | Background & 2-Sentence Problem Pitch | 连续像素攻击 vs. 离散拼图鲁棒性空白；用一张示意图 + 两句话讲清“有界块置换最坏情况评估” | 成员 A（45s） |
| **Slide 3** | Mathematical Modeling (0-1 IP & Cycle Form) | 写出 0-1 置换矩阵 IP 模型（Problem A 固定 $K$ 最大化损失 & Problem B 最小化翻转块数 $k^*$）+ 稀疏轮换分解恒等式 | 成员 A（60s） |
| **Slide 4** | Complexity Analysis & Design Rationale | 搜索空间量级表（$6.97\times 10^{17}$）+ QAP 强 NP-hard 归约直觉 + 一张表讲透为何 MILP / DP / 梯度法失效 | 成员 A（50s） |
| **Slide 5** | Local Search & Simulated Annealing Design | 保界稀疏邻域三算子（`Add-Swap` / `Replace-Target` / `Revert`）示意图 + SA 降温与 Metropolis 跳出局部极值机制 | 成员 A（45s）<br>*(A 合计 ~3m35s)* |
| **Slide 6** | Structure-Aware Sparse Memetic GA | 图示对比：为什么传统 `PMX + Repair` 会破坏好解 vs. 我们的 `Sparse Cycle Crossover`（天然保界）+ `Greedy Backward Pruning` | 成员 B（60s） |
| **Slide 7** | Exp 1: Solver Comparison & Convergence | 同预算 $Q=2000$ 下 5 种求解器的主对比表（含 Wilcoxon $p$-value）、收敛曲线（图 1）与最小半径 $k^*$ CDF（图 2） | 成员 B（55s） |
| **Slide 8** | Exp 2: Scalability ($N=49 \to 784$) & Ablation | 网格规模可扩展性双联图（解质量 & 运行时间 vs. $N$）+ 平均随机打乱 vs. 最坏搜索衰减曲线 + 算子消融 | 成员 B（50s） |
| **Slide 9** | Exp 3: Real-World ImageNet Auditing Cases | 四联视觉对比图（Original / Random-$k^*$ / Same-$k^*$ Masked / Searched-$k^*$），直观落地 AI 安全诊断价值 | 成员 B（30s） |
| **Slide 10** | Conclusion & Takeaway | 3 条精炼总结（问题建模贡献、稀疏结构算子优势、对视觉模型空间鲁棒性的启示） | 成员 B（15s）<br>*(B 合计 ~3m30s)* |

### 4.3 英文技术报告（Technical Report）推荐章节骨架
> **注意**：课件第 1 页明确要求 **Technical Report 必须使用英文撰写**！

1. **Introduction & Problem Background**（应用背景、Random vs. Worst-Case 空白、核心贡献）
2. **Mathematical Formulation**（0-1 Permutation Matrix IP Model、Problem A & Problem B、Disjoint Cycle Representation）
3. **Computational Complexity Analysis**（Exact Derangement Counting in $\mathcal{B}_K$、Strong NP-Hardness via QAP Reduction、Black-Box Query Constraint）
4. **Methodology & Design Rationale**
   - *4.1 Why Metaheuristics over Exact MILP, DP, and Continuous Relaxation*
   - *4.2 Feasibility-Preserving Sparse Neighborhood Operators (Hill-Climbing & SA)*
   - *4.3 Sparse Memetic Genetic Algorithm (Disjoint Cycle Crossover & Greedy Backward Pruning)*
5. **Empirical Evaluation**
   - *5.1 Experimental Setup & Fair Query Accounting (ImageNet-1K, DeiT-T/16, $Q=2000$)*
   - *5.2 Multi-Solver Comparison & Statistical Analysis (Bonus 1)*
   - *5.3 Multi-Dimensional Analysis: Scalability across $N \in \{49, 196, 784\}$, Sensitivity & Ablation (Bonus 2)*
   - *5.4 Real-World Vision Auditing Case Studies & Masking Sanity Check (Bonus 4)*
6. **Conclusion**

---

## 5. 代码实现与实验执行检查清单（供跑实验时逐项核对）

- [ ] **Step 1（不变量与公平预算校验，5 分钟）**：确认所有求解器调用同一个 `QueryBudgetEvaluator(max_queries=2000)`；断言输出排列为 $\{0,\dots,N-1\}$ 的合法全排列、Problem A 恒有 $d_H(\pi) \le K$、总前向次数严格 $\le Q$、且 $K=0$ 时 Fooling Rate 为 `0.0%`。
- [ ] **Step 2（20 张图冒烟验证，~10 分钟）**：在 20 张干净样本上跑通 5 个求解器（$N=196, K=8, Q=2000$），确认 `Sparse Memetic GA` 和 `SA` 的目标值显著高于 `Random Search` 与 `PMX+Repair GA`。
- [ ] **Step 3（100 张图主实验 + 统计检验，~45 分钟）**：跑完 Problem A（$K=8$，主方法跑 3 个 seed）和 Problem B（求 $k^*$），导出每张图的 `.csv/.jsonl` 明细日志，生成 **表 1、图 1（收敛曲线）、图 2（$k^*$ CDF）** 及 **图 4（四联案例图）**。
- [ ] **Step 4（50 张图多尺度 Scalability 实验，~40 分钟）**：跑 $N \in \{49, 196, 784\}$ 与 $K \in \{2, 4, 8, 16, 32\}$ 扫描，生成 **图 3（Scalability 质量与耗时图）** 及算子消融表。
