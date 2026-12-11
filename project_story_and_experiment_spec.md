# 科研项目技术与实验规格书：基于有界置换优化的视觉模型最坏情况空间/顺序鲁棒性评估

> **目标会议**：ICML  
> **文档用途**：为服务器端的研发/实验 Agent 提供完整、自包含的课题故事线、数学形式化定义、算法规格与分阶段实验方案，指导其在现有代码库基础上重构并执行实验验证。

---

## 1. 现有代码库概况与课题重构方向

### 1.1 现有仓库原本在做什么
当前仓库实现了一套基于 ImageNet-1K 的图像块置换搜索流程（主要基于 `DeiT-T/16` 与 `ResNet-18`）：
- 筛选模型初始预测**错误**的验证集样本（$\hat{y}_{\text{orig}} \neq y_{\text{true}}$）；
- 使用**无距离约束的传统遗传算法**（PMX 交叉 + Swap 变异 + 精英保留，支持原图顺序初始化或随机初始化）最小化真值交叉熵 $\mathcal{L}_{\text{CE}}(f(P_\pi), y_{\text{true}})$，搜索能将预测翻转为真值标签的块排列；
- 包含 Grad-CAM、t-SNE 和线性探针（Linear Probing）等可视化与表征分析工具。

### 1.2 为什么要重构、改到什么新故事线上
在误分类样本上利用真值标签 $y_{\text{true}}$ 做无距离约束搜索存在两个本质局限：（1）测试时未知真值标签，无法直接用于推理加速或提点，下游评估标准模糊；（2）无约束的 `PMX` 交叉会大面积打乱整张图像，难以区分“空间结构机制缺陷”与“高维空间强行过拟合”。

因此，我们将项目重构为一个面向 **ICML** 的全新研究课题——**有界置换球内的最坏情况空间与序列顺序鲁棒性审计（Worst-Case Positional & Order Robustness Auditing via Bounded Permutation Optimization）**。请保留仓库原有的数据加载与图像切块工具，在独立的新模块目录（如 `pos_robustness/`）中搭建新实验管线：

| 维度 | 仓库旧管线 | **新课题管线（ICML 目标）** |
|---|---|---|
| **核心研究目标** | 将误分类样本重排翻转为 $y_{\text{true}}$ | **在有界置换球 $\mathcal{B}_K$ 内评估视觉模型的最坏情况空间/序列顺序鲁棒下界** |
| **测试样本集合** | 模型预测**错误**的样本（$\hat{y}_{\text{orig}} \neq y_{\text{true}}$） | 各参评模型在原图上均预测**正确**的公共干净样本（$\hat{y}_{\text{orig}} = y_{\text{true}}$） |
| **优化目标函数** | 最小化 $\mathcal{L}_{\text{CE}}(f(P_\pi), y_{\text{true}})$ | **在 $d_H(\pi, \pi_{\text{orig}}) \le K$ 约束下最大化 C&W Margin Loss**，或求解使预测翻转的**最小经验鲁棒半径 $k^*(I)$** |
| **空间搜索范围** | 全图无约束重排 | **支持区域掩码的有界 Hamming 球 $\mathcal{B}_K(\mathcal{R})$**：统一覆盖**全图搜索**（$\mathcal{R}=V$）、**100% 锁死前景仅重排背景**（$\mathcal{R}=\mathcal{B}$）与**物体内部重排**（$\mathcal{R}=\mathcal{O}$） |
| **核心优化算法** | 传统无约束 GA（`PMX` + `Swap`） | **Sparse Memetic GA**（保界稀疏轮换交叉 + 稀疏交换变异 + 贪心回退局部精修），系统对比 Random、SA 与带修复的 PMX-GA |
| **因果控制基线** | 仅全图随机打乱 | **`Same-K Patch Masking / Token Drop`（同位点遮挡/删块）**、**`Object-Only Random-K`**、**`Paired Random-K`** 及 **BBox 面积门禁** |

---

## 2. 核心科研故事线与立论逻辑

### 2.1 $2 \times 2$ 鲁棒性评估矩阵：严格解耦“局部内容”与“空间/序列顺序”
现代视觉骨干网络——无论是 ViT（全局注意力 + 位置编码）、Vision Mamba / VMamba（1D 状态空间序列扫描）、Swin（局部窗口相对位置编码）还是 ConvNet（局部平移等变卷积）——都将图像表示为 $N$ 个局部块（patches/tokens）的空间网格或一维序列。视觉鲁棒性可分解为两个正交维度：
1. **内容鲁棒性（Content Robustness）**：锁死空间位置不变，扰动像素幅值 $x + \delta$（改变局部特征的 *What*）；
2. **空间/顺序鲁棒性（Spatial / Order Robustness）**：**将所有局部块的像素内容作为多重集 100% 原封不动锁死**，仅扰动块的位置分配/输入顺序 $\pi \in S_N$（改变特征聚合的 *Where / In What Order*）。传统的连续像素攻击（如 PGD）会直接污染底层纹理特征提取器，**在原理上无法单独剥离出位置编码或序列扫描机制的脆弱性**。

将“扰动模态”与“评估强度（平均情况 vs. 最坏情况）”交叉，即可定位本项目的核心空白：

| 鲁棒性维度 | **平均情况（Average-Case：随机采样 $\mathbb{E}[\cdot]$）**<br>衡量随机退化下的期望表现 | **最坏情况（Worst-Case：优化搜索 $\max \mathcal{L}(\cdot)$）**<br>衡量有界半径内的稳定性下界 |
|---|---|---|
| **内容鲁棒性**<br>（锁死空间位置，扰动像素值 $x+\delta$） | $\|\delta\|_p \le \epsilon$ 内的**随机高斯/均匀噪声**；<br>广义常见失真基准（如 ImageNet-C） | 连续梯度或稀疏黑盒对抗搜索：<br>PGD、AutoAttack、C&W、One-Pixel Attack |
| **空间/顺序鲁棒性**<br>（锁死局部块内容，扰动排列 $\pi \in S_N$） | **Random Patch Shuffling**：<br>在置换空间或 $\mathcal{B}_K$ 内均匀随机打乱（代表作：**Naseer et al., NeurIPS 2021**） | **★ 本项目（填补空白）**：<br>在有界置换球 $\mathcal{B}_K$ 内通过**黑盒组合优化**搜索最坏排列 $\max_{\pi \in \mathcal{B}_K} \mathcal{L}_{\text{margin}}(\pi)$ |

**核心立论**：在“内容鲁棒性”中，学术界早已达成共识——抗随机高斯噪声绝不等于像素鲁棒（同样在 $\epsilon=8/255$ 下，随机高斯噪声几乎不掉点，而 PGD 搜索可使准确率跌至接近 $0\%$）。然而在“空间/顺序鲁棒性”中，极具影响力的前人工作（如 Naseer et al., *NeurIPS 2021*）仅凭左下角的**随机打乱**就得出“ViT 对块顺序高度鲁棒”的乐观结论。由于对称群 $S_N$ 离散且不可微，梯度法无法直接应用，**必须依靠针对稀疏置换结构设计的黑盒组合优化算法来测定真实的最坏情况顺序鲁棒下界**——且优化器的搜索能力越强，测出的经验鲁棒上界就越紧致（Tighter Bound）。

### 2.2 为什么必须限制小扰动半径 $K \ll N$？
- 本项目的目标**不是**与 $L_\infty$ 像素加噪比拼“人眼看不出方块接缝的隐蔽性”；在这里，Hamming 错位预算 $K$ 是离散置换空间中的**扰动半径**（严格对标连续鲁棒性中的 $\epsilon$-ball）。
- 当 $K = N$（整图彻底打碎成马赛克）时，全局空间语义已被毁灭，模型分错是**合理的**；真正的结构脆弱性体现在**小半径崩溃（Small-Radius Collapse）**——当 $K \ll N$（例如在 $N=196$ 个块中仅错位 $K \in [2, 8]$ 个块，超过 $95\%$ 的空间布局与 $100\%$ 的局部块内容完好，整体视觉语义清晰保留）时，一个空间聚合机制稳健的模型绝不应发生预测翻转。
- 进一步地，攻破单张图像 $I$ 所需的最小错位块数 $k^*(I)$，直接定义了该样本在离散置换空间中的**经验鲁棒半径（Empirical Permutation Robustness Radius）**。

### 2.3 四大定量证据支柱：彻底排除“小目标被毁”与“单模型数值毛刺”两大审稿质疑

针对顶会审稿人最可能提出的两大核心质疑——*质疑 A：“动了 $K$ 个块导致判错，是不是仅仅因为图里的目标物体本来就很小，换走 $K$ 个块等于把物体直接抹掉了？”* 以及 *质疑 B：“高维空间里费劲搜出来的排列，是不是只是单个网络权重的孤立数值巧合？”*——实验设计内置了四条硬核反证：

1. **恶性位置干扰 vs. 信息丢失（杀手级对照：`Same-K Patch Masking / Token Drop`）**
   - *彻底击破质疑 A*：当算法搜出使样本翻转的最坏排列 $\pi^*$（记被移动的块索引集合为 $M(\pi^*)$，大小 $|M(\pi^*)| = k \le K$）后，立即在原图上对**完全相同的这 $k$ 个位置 $M(\pi^*)$** 做两个零搜索成本对照：
     - **同位点直接涂黑/均值遮挡（`Same-K Patch Masking`）**；
     - **同位点直接丢弃 Token（`Same-K Token Drop`，针对 ViT/Vim 等序列模型）**；
     - 以及**仅在前景物体内部随机打乱 $k$ 个块（`Object-Only Random-K`）**。
   - **因果逻辑**：直接涂黑或删掉这 $k$ 个块所损失的目标物体信息**严格大于**保留它们并换位。只要实验显示“直接涂黑/删掉这 $k$ 个块模型依然高准确率认对（如 $>80\%$），而将它们保留并置于 $\pi^*$ 位置模型反而崩溃”，就无可辩驳地证明：**模型崩溃绝非因为物体信息被毁，而是因为错位块触发了恶性的位置编码/跨位置注意力干扰（Active Positional Interference）**。
2. **目标面积门禁与“100% 锁死前景”子空间受限优化（Foreground-Locked Search）**
   - 利用 ImageNet-1K 官方验证集真值检测框（Bounding Box）：一方面控制目标相对占比（主测试集要求前景块占比 $|\mathcal{O}|/N \ge 20\%$，并额外评测相对物体面积预算 $K \le \rho |\mathcal{O}|$，如最多只允许动目标面积的 $5\% \sim 10\%$）；
   - 另一方面，专门运行**锁死前景子空间优化**（硬约束 $\pi(i) = i, \forall i \in \mathcal{O}$，**前景物体 100% 一块不许动，仅允许在背景块子集 $\mathcal{B}$ 内重排 $\le K$ 个块**）。在此设定下发生的任何掉点，100% 归因于模型对背景空间布局的脆弱捷径依赖，完全不存在“破坏前景物体”的争议。
3. **跨模型迁移性（对标 Ilyas et al., *NeurIPS 2019* 范式）**
   - *彻底击破质疑 B*：在 $|\mathcal{B}_8| \approx 8.4 \times 10^{17}$ 的高维球中，随机打乱不掉点只是因为随机采样几乎必与敏感子空间正交。若源模型上搜出的 $K$-swap 排列迁移到未参与搜索的目标模型上，引发的掉点率显著高于**同图配对随机打乱同样 $k$ 个块（`Paired Random-k`）**，则直接证明搜出的是跨模型共享的系统性脆弱空间结构，而非单模型数值毛刺。
4. **跨架构空间归纳偏置的显著分化**
   - 在常压 `Random K-Shuffle` 下看似同样稳健的不同架构，在最坏情况组合搜索下呈现出截然不同的鲁棒衰减曲线与鲁棒半径 $k^*$，从而构建一把定量审计 **2D 绝对位置编码（ViT/DeiT）**、**窗口相对位置编码（Swin）**、**2D 旋转位置编码（RoPE）**、**1D 状态空间扫描（Vision Mamba）** 与 **纯卷积网络（ResNet / ConvNeXt）** 的统一标尺。

---

## 3. 数学形式化定义

### 3.1 网格划分、轮换分解与区域受限 Hamming 球
- 给定输入图像 $I \in \mathbb{R}^{C \times H \times W}$（标准分辨率 $224 \times 224$），划分为 $N = g \times g$ 个不重叠网格块，索引集记为 $V = \{0, 1, \dots, N-1\}$（主实验 $g=14 \Rightarrow N=196$，块尺寸 $16\times 16$；多尺度可扩展性实验另测 $g=7 \Rightarrow N=49$ 与 $g=28 \Rightarrow N=784$）。
- 记恒等排列为 $\pi_{\text{orig}} = (0, 1, \dots, N-1)$，$P_\pi = \pi(I)$ 为把原图第 $\pi(i)$ 号块放置到网格位置 $i$ 后重构的图像张量（对于 ViT-B/16、DeiT-T/16、Vim-Tiny 等 $16\times 16$ 无重叠线性投影架构，在图像块级重排与在加位置编码前重排 token 序列在数学上严格等价，同时天然兼容 ResNet、Swin、ConvNeXt）。
- **Hamming 置换距离与错位集合**：
  $$d_H(\pi, \pi_{\text{orig}}) = \sum_{i=0}^{N-1} \mathbb{I}\big[\pi(i) \neq i\big], \qquad M(\pi) = \{i \in V \mid \pi(i) \neq i\}, \quad d_H(\pi, \pi_{\text{orig}}) = |M(\pi)|.$$
- **轮换分解恒等式（Cycle Decomposition）**：任意置换 $\pi \in S_N$ 可唯一分解为若干互不相交的非平凡轮换（长度 $\ge 2$ 的不相交环）$C_1, \dots, C_m$，满足：
  $$d_H(\pi, \pi_{\text{orig}}) = \sum_{r=1}^{m} |C_r|, \qquad M(\pi) = \bigsqcup_{r=1}^{m} C_r.$$
  一次最基础的两块对调（2-swap）对应一个长度为 2 的轮换（$d_H = 2$）。
- **带区域约束的有界 Hamming 球**：给定允许移动的位置子集 $\mathcal{R} \subseteq V$ 与整数半径 $K \in [0, |\mathcal{R}|]$：
  $$\mathcal{B}_K(\mathcal{R}) = \big\{\pi \in S_N \;\big|\; d_H(\pi, \pi_{\text{orig}}) \le K \;\;\text{且}\;\; \pi(i) = i, \;\forall i \notin \mathcal{R}\big\}.$$
  - *全图自由模式（Global）*：$\mathcal{R} = V$；
  - *锁死前景模式（Foreground-Locked / Background-Only）*：$\mathcal{R} = \mathcal{B} = V \setminus \mathcal{O}$；
  - *物体内部模式（Intra-Object）*：$\mathcal{R} = \mathcal{O}$。

### 3.2 目标函数与双优化问题
对任意初始预测正确的样本（$\arg\max_c f(I)_c = y_{\text{true}}$），在模型输出 logits $f(P_\pi)$ 上定义无目标 **Carlini-Wagner (C&W) Margin Loss**：
$$\mathcal{L}_{\text{margin}}(\pi) = \max_{c \neq y_{\text{true}}} f(P_\pi)_c - f(P_\pi)_{y_{\text{true}}}.$$
当且仅当 $\mathcal{L}_{\text{margin}}(\pi) > 0$ 时，模型发生预测错误翻转。

1. **Problem A（固定半径 $K$ 的最坏情况损失最大化）**：
   $$\max_{\pi \in \mathcal{B}_K(\mathcal{R})} \; \mathcal{L}_{\text{margin}}(\pi)$$
   - 核心指标：**Worst-Case Robust Accuracy@K (%)** = 在查询预算 $Q$ 内满足 $\max_\pi \mathcal{L}_{\text{margin}}(\pi) \le 0$（即未被攻破）的样本比例。*（注：搜索算法越强，得到的 Robust Acc@K 越低、平均最大 $\mathcal{L}_{\text{margin}}$ 越高，代表逼近的鲁棒上界越紧。）*
2. **Problem B（样本最小经验鲁棒半径求解）**：
   $$k^*(I; \mathcal{R}) = \min_{\pi \in S_N} \; d_H(\pi, \pi_{\text{orig}}) \quad \text{s.t.} \quad \mathcal{L}_{\text{margin}}(\pi) > 0 \;\;\text{且}\;\; \pi(i) = i, \;\forall i \notin \mathcal{R}.$$
   - 若在查询预算 $Q$ 内未找到满足 $\mathcal{L}_{\text{margin}}(\pi) > 0$ 的解，记为右删失（right-censored，$k^* = \infty$），在累积分布曲线 CDF $P(k^*(I) \le k)$ 与分位数统计中保留完整分母，严禁丢弃未攻破样本。

---

## 4. 求解器设计、对照基线与公平黑盒预算控制

### 4.1 严格公平的黑盒查询计费（Query Accounting）
- **定义**：**1 Query (NFE) = 1 张重排图像的 1 次模型前向推理**。
- 实现统一的评估包装器 `QueryBudgetEvaluator(model, max_queries=Q)`：支持 GPU Batch 并行推理、自动统计精确前向次数、支持可选的置换哈希去重缓存（各算法统一开启或关闭以保公平），并在达到预算上限 $Q$（默认 $Q = 2000$，另设 $Q \in \{500, 1000, 2000, 5000\}$ 预算敏感度实验）时强制截断，返回历史最优可行解。
- 同时记录每张图的**精确 NFE** 与 **实际 GPU Wall-Clock 秒数**。

### 4.2 非优化类因果对照基线（零搜索开销）
1. **`Average-Case Global Random-K`**：在 $\mathcal{B}_K(V)$ 内均匀随机生成满足 $d_H(\pi) = K$ 的错排（每图独立采样 5 次取平均准确率）。
2. **`Average-Case Object-Only Random-K`**：仅从前景块集合 $\mathcal{O}$ 中随机抽取 $K$ 个块做随机错排（当 $|\mathcal{O}| \ge K$ 时，每图采样 5 次取平均）。
3. **`Same-K Patch Masking` 与 `Same-K Token Drop`（针对搜索解 $M(\pi^*)$ 的后验因果对照）**：
   - 拿到搜索算法输出的最优排列 $\pi^*$（错位集 $M(\pi^*)$，大小 $k \le K$）后：
   - *Patch Masking*：在**未重排的原图 $I$** 上，将所有属于 $M(\pi^*)$ 的块像素替换为 ImageNet 通道均值（归一化空间即填 0），做 1 次前向推理；
   - *Token Drop（针对 ViT / Vim 等序列架构）*：在 patch embedding 加完位置编码后，直接将 $M(\pi^*)$ 对应的 $k$ 个 token 从序列中删除，仅将剩余 $N - k$ 个 token 送入后续层做 1 次前向推理（对齐 Naseer et al., 2021 的遮挡范式）。

### 4.3 同预算黑盒组合优化求解器（全部支持通用可动子集 $\mathcal{R}$）

1. **`Budgeted Random Search`**：在 $\mathcal{B}_K(\mathcal{R})$ 内独立随机采样 $Q$ 个满足 $d_H \le K$ 的排列（批量推理），取最优值。
2. **`Simulated Annealing (SA)`**：
   - 从 $\pi_{\text{orig}}$ 出发进行长度 $Q$ 的单轨迹搜索，采用几何降温 $T_t = T_0 \alpha^t$ 与 Metropolis 接受准则。
   - *保界邻域提案（严格保证 $\pi' \in \mathcal{B}_K(\mathcal{R})$）*：
     - *Add-Swap*（当 $d_H \le K-2$）：在 $\mathcal{R} \setminus M(\pi)$ 中随机选两块互换（$d_H$ 增加 2）；
     - *Replace-Target*（当 $d_H \ge 2$）：选一个已错位块组，还原其中一个端点并改与 $\mathcal{R} \setminus M(\pi)$ 中的新位置配对（保持 $d_H \le K$）；
     - *Revert-Step*（当 $d_H \ge 2$，小概率）：选 $i \in M(\pi)$ 与 $\pi^{-1}(i)$ 交换还原（使 $d_H$ 减少 1 或 2）。
3. **`Standard GA (PMX + Feasibility Repair)`**：
   - 将仓库原有的 PMX 交叉 + Swap 变异 + 精英保留限制在索引集 $\mathcal{R}$ 上运行。
   - **保界随机修复（Repair）**：因传统 PMX 极易产生 $d_H(\pi) > K$ 的越界子代，评估前若 $d_H(\pi) > K$，随机抽取 $i \in M(\pi)$ 并交换位置 $i$ 与 $\pi^{-1}(i)$，循环直至 $d_H(\pi) \le K$。
   - *对照意义*：定量揭示无视稀疏球结构的传统排列交叉 + 盲目修复如何破坏已发现的高敏交换组合。
4. **`Sparse Memetic GA`（本文核心方法）**：
   - **稀疏轮换种群初始化**：围绕 $\pi_{\text{orig}}$ 生成小半径随机交换个体组成初始种群（在 Problem B 中采用字典序/惩罚适应度：未攻破前最大化 $\mathcal{L}_{\text{margin}}(\pi)$；一旦出现 $\mathcal{L}_{\text{margin}}(\pi) > 0$ 的可行翻转解，优先选 $d_H(\pi)$ 更小者，同 $d_H$ 选 $\mathcal{L}_{\text{margin}}$ 更大者）。
   - **Sparse Cycle Crossover（保界稀疏轮换交叉）**：提取两父代 $\pi_A, \pi_B$ 的不相交非平凡轮换集合 $\mathcal{C}_A, \mathcal{C}_B$；将 $\mathcal{C}_A \cup \mathcal{C}_B$ 随机打乱（或按缓存的单轮换边际收益排序），依次贪心选入与已选轮换**顶点互不相交**且加入后总长度 $\sum |C| \le K$ 的轮换构造子代。**100% 天然保证合法置换且严格落在 $\mathcal{B}_K(\mathcal{R})$ 内，无需破坏性修复**，能高效拼接不同父代发现的独立脆弱位点。
   - **稀疏变异算子**：在 $\mathcal{R}$ 内结合 *Add-Swap*、*Replace-Target*（对活跃错位块做局部搭档替换微调）与 *Revert-Step*。
   - **Memetic 局部搜索精修（Local Search Step）**：
     - *针对 Problem B 的贪心回退精修（Greedy Backward Pruning）*：每当产生新的攻破个体（$\mathcal{L}_{\text{margin}}(\pi) > 0$ 且 $d_H$ 优于当前最优）时，遍历错位索引 $i \in M(\pi)$；若当前仍有 $\pi(i) \neq i$，令 $j = \pi^{-1}(i)$，测试交换位置 $i$ 与 $j$ 后的候选排列 $\pi'$（该操作使 $\pi'(i)=i$，严格令 $d_H$ 减少 1 或 2 且保持合法置换）。只要 $\mathcal{L}_{\text{margin}}(\pi') > 0$ 仍成立，即永久接受还原 $\pi \leftarrow \pi'$，直至不可再约。*（所有精修消耗的前向推理均严格计入总预算 $Q$。）*
     - *针对 Problem A 的精英邻域强化（Elite Partner Intensification）*：每隔若干代对当前最优个体选取一个活跃错位块 $u \in M(\pi)$，用一个小 batch 测试若干候选搭档 $v' \in \mathcal{R}$ 的替换收益并择优更新（计入预算 $Q$）。

---

## 5. 分阶段实验执行方案

### Stage 0：快速冒烟与证伪验证（先跑 50 张图 Pilot Gate，约 15~20 分钟！）
在启动大规模实验前，先构建一个 **50 张图的 Pilot 子集**（`DeiT-T/16` 与 `ResNet-50`/`ResNet-18` 均预测正确，且真值 BBox 面积占比 $\ge 20\%$）：
1. **不变量单元测试（Assertions）**：
   - 校验所有算法输出的 $\pi$ 为合法全排列、锁死区 $\forall i \notin \mathcal{R}$ 恒有 $\pi(i)=i$、Problem A 中恒有 $d_H(\pi) \le K$、总前向次数恒 $\le Q$、且 $K=0$ 时 Robust Acc 严格为 `100.0%`。
2. **核心科学信号快速验真（`DeiT-T/16`, $K=8, Q=2000$）**：
   - 同屏对比 `Global Random-8`、`Object-Only Random-8`、`Same-8 Patch Masking`、`Same-8 Token Drop` 与 `Worst-Case Sparse Memetic GA` 的准确率；
   - 对比 Problem B 下 `Budgeted Random`、`SA`、`PMX+Repair GA`、`Sparse GA (无 Pruning)` 与 `Sparse Memetic GA` 的最小半径 $k^*$ 分布。
3. **检查点**：**跑完 Stage 0 后先输出汇总指标表与 3 组四联可视化图，确认核心信号符合预期后再扩展至 Stage 1–2。**

---

### Stage 1：基准测试集构建与跨架构评测矩阵
- **数据集与官方 BBox 标注映射**：
  - 使用 ImageNet-1K 官方验证集及配套的 ILSVRC2012 验证集 XML 真值框标注（将 BBox 映射至 $g\times g$ 网格：与真值 BBox 面积交叠 $\ge 25\%$ 的块定义为前景集合 $\mathcal{O}$，其余定义为背景集合 $\mathcal{B} = V \setminus \mathcal{O}$）。
  - 固定随机种子抽取类别均衡的**公共干净测试子集**（快速迭代期用 $M = 200$ 张，最终论文大表扩展至 $M = 500$ 张；要求所有主测模型在原图上均预测正确，且主测试集限制 $|\mathcal{O}|/N \ge 0.20$ 以规避极小目标退化情形，同时单独保留一份按小/中/大目标分层的切片用于消融分析）。
- **跨架构评测矩阵（系统覆盖 5 类位置编码与空间聚合归纳偏置）**：
  1. *2D 可学习绝对位置编码 ViT*：`DeiT-T/16`、`DeiT-S/16`、`ViT-B/16`（`timm`）
  2. *分层局部窗口相对位置编码*：`Swin-T`（`swin_tiny_patch4_window7_224`）
  3. *2D 旋转位置编码（RoPE）*：`EVA-02-Tiny` 或 `RoPE-ViT`（`timm` 中对应预训练权重）
  4. *1D 序列扫描状态空间模型（SSM）*：`Vision Mamba (Vim-Tiny)` / `VMamba-T` *（若服务器已安装或可顺畅安装 `mamba-ssm` CUDA 依赖则纳入，与 `DeiT-T/16` 形成 $16\times 16$ 无重叠块的严格公平对决）*
  5. *纯卷积骨干网络*：`ResNet-50`（可附带 `ResNet-18` 对齐历史参考）、`ConvNeXt-T`（`convnext_tiny`）

---

### Stage 2：ICML 五大核心实验模块

#### 实验 1：平均情况 vs. 最坏情况 & “恶性位置干扰”因果反证
- **设置**：在代表性骨干网络上扫描半径 $K \in \{0, 2, 4, 6, 8, 12, 16, 24, 32\}$（$Q = 2000$）。
- **同图五线对比**：
  1. `Global Random-K`
  2. `Object-Only Random-K`
  3. `Same-K Patch Masking`（遮挡搜索解命中的那 $M(\pi^*)$ 块）
  4. `Same-K Token Drop`（序列模型直接删去 $M(\pi^*)$ token）
  5. `Worst-Case Sparse Memetic GA`
- **补充相对物体面积预算曲线**：测试按每个样本前景大小动态分配预算 $K_{\text{rel}}(I) = \lfloor \rho \cdot |\mathcal{O}(I)| \rfloor$（$\rho \in \{0.05, 0.10, 0.15, 0.20\}$，例如最多只允许动目标面积 $5\%\sim 10\%$ 的块）。
- **产出**：核心折线图与对照表，定量展示 `Same-K Masking/Drop`（高准确率）与 `Worst-Case K-Permutation`（低准确率）之间的巨大鸿沟。

#### 实验 2：锁死前景（$\mathcal{R}=\mathcal{B}$） vs. 物体内部（$\mathcal{R}=\mathcal{O}$） vs. 全图（$\mathcal{R}=V$）子空间分解
- **设置**：在 $|\mathcal{O}|/N \in [0.20, 0.70]$ 的样本上，以 $K \in \{4, 8, 16\}$（$Q = 2000$）运行三种受限子空间搜索：
  1. **Foreground-Locked（$\mathcal{R} = \mathcal{B}$）**：前景物体块 **100% 冻结不动**，仅允许重排背景块；
  2. **Intra-Object（$\mathcal{R} = \mathcal{O}$）**：背景冻结，仅允许在物体框内部重排部件块；
  3. **Global（$\mathcal{R} = V$）**（同时统计最优解中前景与背景跨界互换 $\mathcal{O} \leftrightarrow \mathcal{B}$ 所占比例）。
- **产出**：定量拆解视觉模型的空间脆弱性究竟来自“背景上下文捷径”、“物体内部部件组合”还是“前景-背景跨界干扰”。

#### 实验 3：组合优化算法基准对比、消融与多尺度可扩展性
- **设置**：系统对比 `Budgeted Random Search`、`SA`、`Standard GA (PMX+Repair)`、`Sparse GA (无局部精修)` 与 `Sparse Memetic GA`：
  - 固定半径 $K \in \{6, 8, 12\}$ 下的最坏鲁棒准确率与平均最大 $\mathcal{L}_{\text{margin}}$（Problem A）；
  - 最小鲁棒半径 $k^*$ 的均值/中位数/IQR 及 $k^* \le 6$ 的样本攻破占比（Problem B，配成对 Wilcoxon 符号秩检验 $p$-value）；
  - 不同查询预算 $Q \in \{500, 1000, 2000, 5000\}$ 下的收敛曲线（Mean $\mathcal{L}_{\text{margin}}$ vs. NFE）与单图 GPU 实际耗时对比；
  - **多尺度可扩展性（Scalability）**：对比网格分辨率 $N \in \{49\;(7\times 7),\; 196\;(14\times 14),\; 784\;(28\times 28,\; 8\times 8\text{ 像素块})\}$ 下搜索空间剧增时各求解器的性能保持度。

#### 实验 4：跨架构位置编码与序列聚合归纳偏置审计
- **设置**：在同一批公共干净样本上，评测 Stage 1 列出的全部 5 类架构在 `Global Random-K` 与 `Worst-Case Sparse Memetic GA` 下的表现。
- **产出**：跨架构 `Robust Acc@K` 衰减曲线与经验鲁棒半径 $k^*(I)$ 累积分布（CDF）图，揭示绝对位置编码、窗口相对位置编码、RoPE、1D SSM 扫描及卷积归纳偏置在最坏情况位置扰动下的本质差异。

#### 实验 5：跨模型迁移矩阵与高显著位点机制分析
1. **跨模型迁移矩阵（零额外搜索成本）**：
   - 取多个代表性源模型（如 `DeiT-T/16`、`Swin-T`、`Vim-Tiny`、`ResNet-50`）在 $K=8$ 与 $K=16$ 下搜出的最坏排列 $\pi^*$，交叉喂给所有目标模型；
   - 每个样本严格配对测试 **`Paired Random-k`**（在同一张图、同一可动域 $\mathcal{R}$ 内生成 10 次具有**完全相同错位数 $d_H(\pi^*)$** 的随机排列取均值），汇报迁移掉点率（Transfer Fooling Rate %）、$\Delta p_{y_{\text{true}}}$ 及成对显著性检验 $p$-value。
2. **高显著位点富集度与空间跳跃距离统计**：
   - 用单块遮挡法计算原图上每个块的真实判别重要度 $s_i = f(I)_{y_{\text{true}}} - f(\text{Mask}_i(I))_{y_{\text{true}}}$（每图仅需 batch=196 的 1 次并行前向推理，比 Grad-CAM 更精确且跨架构完全统一）；
   - 统计最小攻破排列 $M(\pi^*)$ 命中每张图 **Top-10% 最重要块**的富集倍数、块在 2D 平面上的物理跳跃欧氏距离 $\|\text{coord}(i) - \text{coord}(\pi^*(i))\|_2$ 以及跨界互换比例。
3. **四联诊断可视化面板**：
   - 导出 $k^* \in \{2, 4, 6\}$ 的高清四联对比图（用彩色细框标出发生变动的槽位）：
     `(a) Original (Correct)` | `(b) Random k*-Swap (Correct)` | `(c) Same-k* Masked (Still Correct!)` | `(d) Searched k*-Swap (Misclassified!)`。

---

## 6. 工程实现与科研诚信门禁（Claim-Evidence Gate）

1. **非破坏性模块化开发**：在仓库内新建独立目录（如 `pos_robustness/`）组织数据集构建、评估包装器、求解器与绘图脚本，不要覆盖旧脚本。
2. **结构化落盘与可复现性**：固定随机种子（核心对比表做 3 个种子的均值/方差校验）；每张图的实验结果逐行落盘为 `.jsonl` / `.csv`，至少包含字段：`image_id`, `synset`, `true_label`, `bbox_patch_ratio`, `model`, `regime_R`, `K`, `Q`, `solver`, `best_margin`, `fooled`, `same_k_mask_correct`, `same_k_drop_correct`, `k_star`, `nfe_used`, `wall_time_sec`, `displaced_cycles`。
3. **严格的证据门禁**：
   - 所有比率指标必须写明完整样本分母 $M$；Problem B 中预算内未翻转的样本必须按右删失（$k^* = \infty$）规范计入分母与 CDF，严禁仅在成功子集上计算均值来夸大效果。
   - 如实汇报所有正负现象与边界条件（例如：若同族 ViT$\to$ViT 迁移率极显著而跨族 ViT$\to$ConvNet 迁移较弱，请完整汇报整个迁移矩阵——这种不对称性本身就是架构专属位置编码捷径的直接证据）。
