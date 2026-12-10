# JaxPIP 推理引擎深度优化与 Profiling 全记录

> **范围与约束**
> - **只动推理，不碰基组生成器**：`jaxpip/basis/msa.py` 与 `pyproject.toml` 零改动（无任何新增第三方依赖，仅依赖环境原有的 `jax`、`numpy`、`equinox`、`ase`）。
> - **全工作负载覆盖**：单构型（`B = 1` 的 `Descriptor` / `Energy` / `Energy + Forces` / `Hessian` / ASE `JaxPIPCalculator`）、中小批训练（`B = 256` `E+F` + `eqx.filter_value_and_grad` 参数求导）、大规模 DMC 批推理（`B = 4,096 .. 30,000`）。
> - **双端双精度覆盖**：本地 Apple Silicon Mac CPU（`FP64`，JAX `0.10.2`）与远程集群 `NVIDIA GeForce RTX 4090` GPU（Ada `sm_89`，`FP64` 与关闭 TF32 的 `IEEE-FP32 highest`，JAX `0.9.0` CUDA `12.9` + `Pallas Triton`）。
> - **真实大基组压力覆盖**：基于 `JaxPIP-Basis-Library` 中的 PIP 与基础不变量（Fundamental Invariants, FI）基组，跨度从 `H2O`（10 项）、`CH4`（`3,003` 项）、`(HF)_3`（`15,504` 项）、`MOL_4_2_6`（`54,264` 项）、`FI_A4B4C2`（`256,458` 项）、`MOL_6_2_1_5`（`749,398` 项）直至 18 原子 **`A10B8`（`1,296,935` 项）**。
> - **100% 生态兼容**：历史 `.eqx` 模型文件二进制无缝加载（已用真实训练模型 `h3f3_jaxpip_network.eqx` 验证）、`.basis_matrix` / `.poly_seg_ids` 属性向后兼容、`jax.jacfwd` 前向自动微分兼容、`jax2onnx.to_onnx` + `onnxruntime` 动态符号 batch `("B", N, 3)` 导出兼容。

---

## 目录

1. [第一阶段：初始基线 Profiling 与五大根因定位](#1-第一阶段初始基线-profiling-与五大根因定位)
2. [第二阶段：数学重构——代数不变量环、顶层权重折叠与欧拉切空间导数](#2-第二阶段数学重构代数不变量环顶层权重折叠与欧拉切空间导数)
3. [第三阶段：迭代演进与 Profiling 踩坑全记录（12 个关键坑与解法）](#3-第三阶段迭代演进与-profiling-踩坑全记录12-个关键坑与解法)
4. [第四阶段：最终三后端自适应架构设计](#4-第四阶段最终三后端自适应架构设计)
5. [第五阶段：子进程隔离端到端 Before-vs-After 基准数据总表](#5-第五阶段子进程隔离端到端-before-vs-after-基准数据总表)
6. [第六阶段：代码改动清单与测试覆盖](#6-第六阶段代码改动清单与测试覆盖)

---

## 1. 第一阶段：初始基线 Profiling 与五大根因定位

原版 `JaxPIP` 的核心求值链路非常直观：

```python
# 原版 PolynomialDescriptor.__call__
r = jnp.linalg.norm(xyz[_idx_i] - xyz[_idx_j], axis=-1)               # (D,)
flat_monos = jnp.exp(jnp.dot(basis_matrix.astype(dtype), -r / alpha))  # (M,)
p = jax.ops.segment_sum(flat_monos, poly_seg_ids, num_segments=P)      # (P,)
```

我们对代表性中等体系 `(HF)_3`（`MOL_3_3_5`：6 原子，$D = 15$ 个核间距，$P = 739$ 个 PIP 多项式，$M = 15,504$ 个展开单项式）以及 `JaxPIP-Basis-Library` 中的大基组在 CPU 与 `RTX 4090` 上做了逐算子拆解计时，定位出以下 **5 个核心性能瓶颈**：

### 瓶颈 1：`jnp.exp` 海量超越函数 + `jax.vmap(segment_sum)` 非向量化散射归约
在本地 Mac CPU 上对 `(HF)_3` 运行 `B = 4,096` 批推理（原版耗时 **`142.5 ms` ~ `545 ms`**，随内存压力波动），拆解三个子算子的独立耗时：
- `basis_matrix @ (-r / alpha)`（`(4096, 15) @ (15, 15504)` GEMM）：`16.6 ms`
- `jnp.exp(...)`（对 $4096 \times 15504 = \mathbf{6.35 \times 10^7}$ 个 `float64` 做超越函数 `exp`！）：**`42.9 ms`**
- `jax.vmap(jax.ops.segment_sum)`（在 batch-first 内存布局 `(4096, 15504)` 上按内维做间接寻址累加）：**`101.4 ms`（占总耗时 > 70%！）**
  - **原因**：`jax.vmap(segment_sum)` 把 batch 维放在 `axis=0`、把被归约的 `M` 维放在 `axis=1`。CPU 无法沿 `B` 维做连续 SIMD（NEON/AVX）向量化散射；而在 `RTX 4090` GPU 上，XLA 生成 `input_scatter_fusion` 原子累加核，大量线程争抢 L2 Cache 同一批多项式槽位（`FP64` 耗时 **`124.9 ms`**，`FP32` 耗时 **`34.1 ms`**）。

### 瓶颈 2：`(B, M)` 中间张量显存/内存爆炸与 `B >= 10,000` CUDA 崩溃
原版必须先在全局显存（HBM）或主存中完整实例化形状为 `(B, M)` 的 `flat_monos` 张量：
- **大基组直接 OOM**：对于 `A10B8.json.gz`（18 原子，$D = 153$，$P = 179$，$M = 1,296,935$），当 `B = 4,096` 时，仅 `flat_monos` 一个 `float64` 张量就需要：
  $$4096 \times 1,296,935 \times 8\text{ B} = \mathbf{42.50\text{ GB}}$$
  在 `24 GB` 显存的 `RTX 4090` 上直接触发 `RESOURCE_EXHAUSTED` OOM（即使 `MOL_6_2_1_5` 的 `749,398` 项也需要 `24.56 GB`，同样 OOM）。
- **大 DMC Walker 数直接触发 XLA Scatter Fusion 崩溃**：在真实 `(HF)_3` 模型 `h3f3_jaxpip_network.eqx` 上，哪怕总显存空闲 `24,083 MiB`，只要单次调用 `B >= 10,000`（如 DMC 常用的 `B = 30,000` walkers），原版 XLA 生成的 `input_scatter_fusion` 核会因广播 `poly_seg_ids` 与内部缓冲区膨胀直接在 `cuLaunchKernel` 阶段报：
  `RESOURCE_EXHAUSTED: Failed to launch CUDA kernel: input_scatter_fusion ... CUDA_ERROR_OUT_OF_MEMORY`。这也是此前跑 DMC 不得不手工按 `chunk_size = 4096` 切片的根本原因。

### 瓶颈 3：`PolynomialDescriptor.__init__` 初始化极慢（中基组 `0.4–1.0 s`，百万项基组 `45–143 s`！）
原版 `__init__` 存在三处严重开销：
1. `get_basis_info` 与 `flatten_basis` 对三层嵌套 Python `list` 做多次纯 Python 列表推导遍历；
2. `jnp.array(exponents, dtype=jnp.uint8)` 直接向 JAX 传入嵌套 Python `list`（在 `A10B8` 上包含 $1.297 \times 10^6 \times 153 \approx \mathbf{1.98 \times 10^8}$ 个 Python `int` 对象！光这一步在 Mac 上耗时 **`88–143 秒`**、在集群 Xeon 上耗时 **`45.5 秒`**，且瞬间吃掉 `> 14 GB` 主机内存）；
3. `bool(jnp.all(jnp.diff(self.poly_seg_ids) >= 0))` 在未 JIT 状态下同步编译并启动 2 个 XLA 核去检查一段**按构造本来就单调递增**的 `segments` 数组（中小基组白白耗掉 `350–450 ms` 的冷编译开销）。
4. `_kernel` 闭包内每次 trace 都写 `self.basis_matrix.astype(self.dtype)`，在大基组下每次转换都会把 `uint8` 矩阵在运行时扩展 8 倍成 `float64`。

### 瓶颈 4：`FeatureScaler.rescale_p` 批内逐样本广播浮点除法
原版写法：
```python
2.0 * (p - self.p_min) / (self.p_max - self.p_min + self.eps) - 1.0
```
在 `vmap(B=4096)` 下对 `(4096, P-1)` 张量执行逐元素除法（`(HF)_3` 上每次调用做 $3.02 \times 10^6$ 次 `float64` 除法，吞吐比 FMA 慢 8–16 倍）。实际上 `scale = 2.0 / (p_max - p_min + eps)` 与 `offset = -1.0 - p_min * scale` 完全与构型无关，改写为 `p * scale + offset` 后，在 `jax.vmap` 中 `scale` 和 `offset` 作为 unbatched 张量会被 JAX 自动提升（hoist）到 batch 循环外只算一次，批内只剩一条单周期 FMA 指令。

### 瓶颈 5：笛卡尔全维求导、净力均值修正与 ASE `JaxPIPCalculator` 调度损耗
1. 原版 `get_energy_and_forces` 对 `(N_atom, 3)` 笛卡尔坐标直接 `jax.value_and_grad`，结尾还要再做一次 `f = -(g - jnp.mean(g, axis=0))` 消除浮点净力漂移；`get_hessian` 直接在 $3N$ 维笛卡尔空间做 `jax.hessian`（例如 `CH4` $3N = 15$ 个切向量，而核间距维数其实只有 $D = 6$！）。
2. `JaxPIPCalculator` 的三个内部闭包使用了 `@eqx.filter_jit`：虽然入参只有一个纯 `jax.Array` `xyz`，但每次 ASE MD 步都会在 Python 层遍历过滤一遍 PyTree（约 `40–80 µs`/步开销，而 `@jax.jit` 走 C++ fast-path 仅需 `~0.5 µs`）。
3. `JaxPIPCalculator` 请求 `"hessian"` 时先调 `get_energy_and_forces(xyz)`，再调 `get_hessian(xyz)`，把前向能量与一阶梯度完整重复算了一遍。

---

## 2. 第二阶段：数学重构——代数不变量环、顶层权重折叠与欧拉切空间导数

### 2.1 对称群轨道的代数不变量环分解（Invariant-Ring Reduction）
对于固定分子对称群 $G \le S_N$，每一个 PIP 基函数都是单项式在 $G$ 作用下的轨道和（Orbit Sum）：
$$p_k(y) = \sum_{e \in O_k} y^e, \qquad y_d = \begin{cases} \exp(-r_d / \alpha), & \text{Morse} \\ \alpha / r_d, & \text{Reciprocal} \end{cases}$$
由交换代数与不变量理论，齐次不变量环 $\mathbb{R}[y]^G$ 由少量低阶生成元（Primary / Secondary Invariants）代数生成。高阶轨道的乘积 $p_i(y)\,p_j(y)$（其中 $\deg p_i + \deg p_j = d$）本身仍然是 $d$ 阶 $G$-不变齐次多项式，因此必可唯一分解为 $d$ 阶各轨道的**非负整数线性组合**：
$$p_i(y)\,p_j(y) = \sum_{t \in \mathcal{T}_d} M_{(i,j),\,t}\, p_t(y), \qquad M_{(i,j),\,t} \in \mathbb{Z}_{\ge 0}.$$

**单代表元快速精确建矩阵技巧（无需展开双轨道笛卡尔积！）**：
直接展开 $O_i \times O_j$ 需要 $|O_i|\cdot|O_j|$ 次幂指数加法；但因为 $p_i p_j$ 是严格 $G$-不变的，每个目标轨道 $O_t$ 中的所有单项式出现次数完全相等！因此只需取 $O_i$ 的**第一个代表元** $e_{i,0}$ 与 $O_j$ 中各单项式相加（仅 $|O_j|$ 项，始终把更长的轨道交换为 $i$、更短的轨道作为 $j$！），对 64-bit 随机内积哈希值做一次 `np.searchsorted` + 一维 `np.bincount`，再用 $|O_i| / |O_t|$ 缩放，即可在几毫秒内精确构造整数关系矩阵 $M$（并通过 `|M - rint(M)| < 1e-9` 做 100% 严格整数校验，绝不引入近似！）。

随后对 $M$ 做列优先级稀疏高斯消元，将 $d$ 阶轨道划分为**可约列（Solved Orbits, $p_{\text{sol}, d}$）**与少量**不可约列（Irreducible Orbits, $p_{\text{irr}, d}$）**：
$$p_{\text{sol}, d} = p_{\text{prod}, d}\, W_{p, d} + p_{\text{irr}, d}\, W_{i, d}, \qquad W_{p, d} = M_{\text{sol}}^{-T},\quad W_{i, d} = -M_{\text{irr}}^T M_{\text{sol}}^{-T}.$$

**真实基组化简效果**：
- `CH4`（`MOL_4_1_5`, `208` PIPs, `3,003` 单项式）$\longrightarrow$ 仅剩 **`391`** 个不可约单项式（**压缩 `7.7x`**）+ 2 步小矩阵乘法；
- `(HF)_3`（`MOL_3_3_5`, `739` PIPs, `15,504` 单项式）$\longrightarrow$ 仅剩 **`983`** 个不可约单项式（**压缩 `15.8x`**）+ 3 步矩阵乘法，`FP64` 误差 `~10^{-14}`；
- `MOL_4_2_6`（`1,431` PIPs, `54,264` 单项式）$\longrightarrow$ 仅剩 **`1,753`** 个不可约单项式（**压缩 `31.0x`**）+ 4 步矩阵乘法；
- `MOL_6_2_1_5`（9 原子 `3,234` PIPs, `749,398` 单项式）$\longrightarrow$ 仅剩 **`66,919`** 个不可约单项式（**压缩 `11.2x`**）。

### 2.2 顶层读出矩阵结合律折叠（Top-Degree Readout Folding）
在 PIP 能量模型中，最高阶 $d_{\max}$ 往往占总轨道数的 60%–75%（例如 `(HF)_3` 共 `739` 个 PIP，仅 5 阶就有 `473` 个可约轨道！）。
对于线性模型 $V = p \cdot c$ 以及神经网络首层 $h_0 = (p_{1:} \odot s + o) W_0^T + b_0 = p A_{\text{full}} + b_{\text{eff}}$（其中输出列数 $H_1 \in \{1, 10, 32, 64\} \ll n_{\text{sol, top}}$）：
我们将**所有不可约轨道 $p_{\text{irr, all}}$ 在第 0 步一次性放入 `p_run`**，于是顶层能量/首层激活可写为：
$$p_{\text{pre}} A_{\text{pre}} + \big(p_{\text{prod, top}} W_{p,\text{top}} + p_{\text{irr, top}} W_{i,\text{top}}\big) A_{\text{sol}} = p_{\text{pre}} \underbrace{\big(A_{\text{pre}} + \Pi_{\text{irr, top}}^T W_{i,\text{top}} A_{\text{sol}}\big)}_{\tilde{A}_{\text{pre}}\text{（批外一次性折叠！）}} + p_{\text{prod, top}} \underbrace{\big(W_{p,\text{top}} A_{\text{sol}}\big)}_{\tilde{A}_{\text{top}}\text{（批外一次性折叠！）}}$$
这样：
1. **顶层 `473` 个轨道根本不需要在运行时显式算出**；
2. 甚至连 $W_{i,\text{top}}$ 这一项也因为 $p_{\text{irr, top}}$ 早已在 $p_{\text{pre}}$ 中而**被零成本吸收进 $\tilde{A}_{\text{pre}}$**，运行时少做一次完整 GEMM、一次 Gather 和一次 Concat！

### 2.3 欧拉齐次算子恒等式消除反向与二阶导的 `scatter_add`
对不可约单项式 $m_m(y) = \prod_{d=1}^D y_d^{e_{m,d}}$：
- **正向**：构造 $y_{\text{pad}} = [1, y_1, \dots, y_D]$，用展开的 1-based 因子表 `factor_rows[0..K-1]` 直接做 $K-1$ 次向量乘法 $m = \prod_{c=0}^{K-1} y_{\text{pad}}[f_c]$——**零次 `exp()` 超越函数调用**！
- **导数陷阱与解法**：如果让 JAX 自动对 `y_pad[..., f_row]` 求逆向导数（VJP），Gather 的伴随算子是 **`scatter_add`**，在 `vmap` 和 `hessian` 下会生成 $K$ 个极慢的原子散射核。利用单项式是欧拉对数微分算子 $y_d \frac{\partial}{\partial y_d}$ 的本征函数：
  $$\mathrm{d}m_m = m_m \sum_{d=1}^D e_{m,d} \frac{\mathrm{d}y_d}{y_d} \implies \mathrm{d}m = m \odot \left(\left(\frac{\mathrm{d}y}{y}\right) E_{\text{irr}}^T\right)$$
  用 `@jax.custom_jvp` 注册这条切空间规则后：
  - JAX 自动转置出的 **逆向梯度（VJP）** 变成纯矩阵乘法 $\bar{y} = \frac{1}{y} \odot \big((\bar{m} \odot m) E_{\text{irr}}\big)$（**零 `scatter_add`！**）；
  - JAX 自动复合出的 **二阶导数（`jacfwd(grad)` Hessian）** 也全部由纯 BLAS `GEMM` 构成（**一阶、二阶均零 `scatter_add`！**）。

### 2.4 $D$ 维核距离空间解析力与解析几何曲率 Hessian
定义有向原子-键关联矩阵 $S_{\text{inc}} \in \{-1, 0, +1\}^{N_{\text{atom}} \times D}$：对第 $d = (i, j)$ 对（$i < j$），$(S_{\text{inc}})_{i, d} = +1,\ (S_{\text{inc}})_{j, d} = -1$。
1. **解析力（自动严格零净力）**：
   只对标量势能函数 $V(y)$ 在 $\mathbb{R}^D$ 上求 `V, g_y = jax.value_and_grad(V_from_y)(y)`，记 $w_d = g_{y,d} \frac{y'_d(r_d)}{r_d}$，则笛卡尔梯度由一次极小矩阵乘法给出：
   $$\nabla_{\mathbf{x}} V = S_{\text{inc}} \big(w \odot \Delta\mathbf{x}\big) \in \mathbb{R}^{N_{\text{atom}} \times 3}, \qquad \mathbf{F} = -\nabla_{\mathbf{x}} V.$$
   因为 $S_{\text{inc}}$ 每列元素之和恒为 $+1 - 1 = 0$，$\sum_{a=1}^{N_{\text{atom}}} \mathbf{F}_a \equiv \mathbf{0}$ 在代数上恒成立（机器精度 `~10^{-16}`），省去了原版的 `jnp.mean` 修正核。
2. **解析 Hessian（联合单趟算出 `(E, F, H)`）**：
   当 $D \le 3 N_{\text{atom}}$（至多 7 原子体系均满足，例如 `CH4` $D=6 \ll 3N=15$，`(HF)_3` $D=15 < 3N=18$）时，在 $\mathbb{R}^D$ 上通过**单趟** `jacfwd(value_and_grad, has_aux=True)` 同时拿到 $V, g_y = \nabla_y V$ 与 $H_y = \nabla_y^2 V$，再用闭式链式法则合成笛卡尔 Hessian：
   $$H_{\text{cart}} = J_{y,x}^T H_y J_{y,x} + \sum_{d=1}^D S_{\cdot, d} S_{\cdot, d}^T \otimes B_d, \qquad B_d = g_{y,d}\frac{y'_d}{r_d} I_3 + g_{y,d}\left(y''_d - \frac{y'_d}{r_d}\right)\hat{\mathbf{r}}_d\hat{\mathbf{r}}_d^T.$$
   不仅切向量维数从 $3N$ 降到 $D$，而且给 ASE `JaxPIPCalculator` 提供了**单趟同时返回 `(energy, forces, hessian)`** 的能力。

---

## 3. 第三阶段：迭代演进与 Profiling 踩坑全记录（12 个关键坑与解法）

下面按时间顺序完整记录本次优化过程中在 Profiling 和对拍里踩到的 **12 个真实工程/数值坑** 及其解决方案：

### 坑 1：`scipy.linalg.qr(..., pivoting=True)` 与 `np.linalg.qr` 在 macOS 上高达 `800–1,800 ms` 且引入额外依赖
- **现象**：最早用列主元 QR 分解在初始化阶段挑选可约轨道与不可约轨道，`(HF)_3` 的 5 阶矩阵初始化耗时超过 `1.5 秒`，且 `scipy` 不在 `pyproject.toml` 声明依赖中。
- **根因**：关系矩阵 $M$ 极度稀疏（每行仅 2–6 个非零元，非零率 `< 1%`），调用稠密 LAPACK `dgeqp3` / Householder QR 做了数亿次无效 `0.0` 乘加。
- **解法**：编写纯 NumPy 稀疏感知高斯消元 `_select_pivots_sparse`——按行非零元升序排好后，每次消元仅用 `np.flatnonzero` 提取枢轴列与枢轴行的非零下标子集做 `A[np.ix_(rows_idx, cols_idx)] -= ...` 更新，最后仅对选出的 `rank × rank` 可逆子块做一次 `np.linalg.solve`。消元耗时从 `1,500 ms` 暴降至 **`< 15 ms`**，零 `scipy` 依赖。

### 坑 2：列归一化导致大尺寸轨道被留作“不可约列”（`2,305` 项 vs `983` 项！）
- **现象**：初版对 $M$ 按目标轨道长度 $|O_t|$ 缩放后直接按列范数选主元，结果 `(HF)_3` 留下了 `2,305` 个不可约单项式，而不是最优的 `914–983` 个。
- **根因**：除以 $|O_t|$ 后，包含 `36` 个单项式的最大轨道列范数反而最小！标准列主元策略把小轨道（长度 1–3）优先消掉了，却把长度 36 的重轨道留在了不可约集合里。
- **解法**：在 `_select_pivots_sparse` 中显式传入 `col_priority = orbit_len`，严格按 **`-orbit_len` 降序** 优先将最长的轨道选入被解出的 `sol_cols`（把最短的轨道留作 `irr_cols`），不可约单项式立刻从 `2,305` 压到 **`983`**（叠加 `min_saved_monos=256` 剪枝后）。

### 坑 3：`np.add.at` 组装乘积关系矩阵耗时 `2,950 ms`
- **现象**：在向量化统计乘积落入各目标轨道的频次时，初版使用 `np.add.at(M, (pair_id, hit_col), weights)`，在 `(HF)_3` 上单次耗时接近 `3 秒`。
- **根因**：NumPy 的 `np.add.at` 在 Python C-API 层走非缓冲逐元素类型分发循环，比 `np.bincount` 慢三个数量级。
- **解法**：先将有效乘积对紧凑重编号为 `0 .. n_good - 1`，再压平为一维下标 `flat_rc = compact_r * n_t + hit_col`，调用一次 C 原生 `np.bincount(flat_rc, weights=w_i, minlength=n_good * n_t).reshape(n_good, n_t)`，耗时从 `2,950 ms` 降至 **`< 1 ms`**。

### 坑 4：真实数据集 `FI_A4B.json.gz` 存在完全相同的重复轨道！
- **现象**：扫描 `JaxPIP-Basis-Library/FI/kjshao-FI/FI_A4B.json.gz`（32 个 FI，357 个单项式）时，单项式唯一哈希校验发现碰撞报警。
- **排查**：检查原始 JSON 发现该基组文件中**第 1 号轨道与第 3 号轨道等共有 13 处完全重复的多项式**（32 个轨道中只有 19 个唯一轨道）！如果直接假定“不同轨道的单项式互不相交”，哈希查找表就会冲突失效。
- **解法**：在 `CompiledBasisPlan.__init__` 入口增加 `(orbit_len, sum_hash)` 签名桶 + 排序后幂指数逐字节精确比对（`np.array_equal`）的轨道去重层：先在唯一轨道集上完成不变量环编译与求值（`32 -> 19` 顺便白省 40% 算力），最后在输出端用 `final_perm` gather 还原、在权重折叠端用 `segment_sum` 合并重复轨道权重。实测 `FI_A4B` 最大误差 **`2.22e-16`**。

### 坑 5：Prototype v1 微内核过多（~30 个算子）导致 GPU 单点 `B = 1` 启动延迟倒挂
- **现象**：Prototype v1 对不可约项也做了多级因子池化（`pool_layers`），总 HLO 拆成了 ~25–30 个小核。结果 `B = 4,096` 在 `RTX 4090` 上快了 90x–230x，但单构型 `E+F (1)` 却从原版的 `18 µs` 退化到了 `72 µs`。
- **根因**：`RTX 4090` 拥有 16,384 个 CUDA 核心，在 `B = 1`、`M = 15,504` 时实际算力耗时 `< 2 µs`，**95% 的耗时都是 `N_kernels × ~3.5 µs` 的 CUDA 驱动核启动开销（Kernel Launch Latency）**！
- **解法（双管齐下）**：
  1. 砍掉所有小收益环步骤（`min_saved_monos = 256`），将所有高阶不可约轨道合并为 1 次 `y_pad` 连乘 + 1 次 GEMM 并前置到 `p_run` 起点；
  2. 在 GPU 上对 `M <= 65,536` 的基组引入编译期 **单波前（Single-Wave）分流**（`_should_use_gpu_1wave`）：当 `B * M` 不足一个 GPU 波前（`FP64 < 10^6`、`FP32 < 6×10^6`）时，`E+F` 与 `Hessian` 直接走零环启动开销的单趟 $u$-空间解析求导（其中线性模型利用 $\sum_k c_k p_k = \sum_m c_{\text{seg}[m]} m_m$ 甚至**完全消除了 `segment_sum`**，使 `(HF)_3` `Linear E+F (1)` 在 `FP32` 下从 `14.8 µs` 压到 **`12.8 µs`**！）。

### 坑 6：JAX `0.9.0` 在 `RTX 4090` 上调用 `pl.pallas_call` 默认走 Hopper `mosaic_gpu` 报错 `unsupported TMA dtype f64`
- **现象**：首次在 `RTX 4090` 上测试 `FP64` `pallas_call` 时直接抛出 `ValueError: unsupported TMA dtype f64`，且环境中尝试 `import triton` 报 `ModuleNotFoundError: No module named 'triton'`。
- **排查**：
  1. JAX `0.9.0` 在 GPU 上将 `pallas_call` 的默认后端切到了面向 H100 Hopper TMA 的 `mosaic_gpu`，不支持 Ada 架构的 `f64`；显式指定 **`backend="triton"`** 后立刻走通！
  2. 虽然 Python 环境中没有独立的 `triton` wheel，但 `jaxlib` 在 C++/MLIR 层内置了 `jaxlib.triton` 编译器，且公开原语位于 **`jax.experimental.pallas.triton`（`plgpu.load`、`plgpu.store`、`plgpu.atomic_add`）**（注意 JAX 0.9 中不再有顶层 `pl.load`）。
  3. 同时注意 `input_output_aliases={idx: 0}` 在 Pallas 中会把被复用的输入缓冲区**同时作为输入 Ref 和输出 Ref 传给 kernel 函数**（参数个数 `+1`）。

### 坑 7：CUDA 硬件限制 `gridDim.y <= 65,535`
- **现象/隐患**：在二维 Pallas Grid 设计中，如果把批维度放 `grid[0]`、把单项式 Tile 维 `N_tiles` 放 `grid[1]`（`gridDim.y`），当超大规模基组的单项式数超过 $65535 \times 128 \approx 8.38 \times 10^6$ 时会直接触发 CUDA 硬件 `gridDim.y` 越界错误。
- **解法**：统一将 **`N_tiles` 放在 `grid[0]`（`gridDim.x` 上限为 $2^{31}-1$），将 `grid_b` 放在 `grid[1]`**，既彻底规避硬件网格上限，又让相邻 CTA 顺序扫过连续因子表以最大化 L2 Cache 命中率。

### 坑 8：Pallas 反向核在 `B = 256` 下出现跨 SM L2 原子写串行化（`FP64` 与 `FP32` 耗时完全一样都是 `38 ms`！）
- **现象**：在 `A10B8`（129.7 万项）上首次跑 `Pallas` `E+F vmap(256)` 时，发现 `FP64` 耗时 `38.72 ms`，切到 `FP32` 耗时竟然还是 `37.13 ms`（而 `B = 4,096` 16 倍数据量的正向在 `FP32` 下只需 `11.49 ms`）！
- **根因**：`FP64` 与 `FP32` 耗时完全一致是典型的**原子写冲突瓶颈**信号！在 `B = 256, BB = 32` 时只有 `grid_b = 8` 个批分块，每个 `pid_b` 下有 **`10,133` 个 Tile CTA 同时向同一块 `[32, 153]` 的 `gy_ref` 执行 `plgpu.atomic_add`**，导致 128 个 SM 在同一批 L2 Cache Line 上严重排队。
- **解法（双层优化）**：
  1. **3D 多路分片（Multi-Split Privatization）**：分配形状为 `(n_split, B, D)` 的私有累加缓冲区（`n_split = min(NT, max(1, 256 // grid_b))`），每个 Tile 按 `split_id = pid_t % n_split` 写入互不重叠的分片，最后做一次极轻量的 `jnp.sum(gy_part, axis=0)`。`FP64` 下 `FI_A4B4C2` `E+F(256)` 立刻从 `14.34 ms` 降到 **`7.12 ms`**，`A10B8` 从 `38.7 ms` 降到 **`27.8 ms`（提速 `7.67x`）**！
  2. **`FP32` 中大批零原子分块 `cuBLAS SGEMM` 反向**：Ada 架构（`RTX 4090`）的 `FP32` 算力（`82.6 TFLOPS`）是 `FP64`（`1.29 TFLOPS`）的 **64 倍**，在 `FP32` 下 L2 原子指令吞吐上限反而慢于 Tensor/SIMT 核心矩阵乘。因此当 `dtype == float32` 且 `B >= 32, M_irr > 32,768` 时，正向依然跑零显存开销的 **Pallas Triton 核**，反向自动切换为 `chunk_m = 32,768` 的流式 `lax.scan` `gm_blk @ e_blk.astype(fp32)` **纯 `cuBLAS SGEMM`**（零原子操作，峰值工作显存仅 `32 MB`！），使 `MOL_6_2_1_5`（74.9 万项）`FP32 E+F(256)` 从 `4.06 ms` 直接杀到 **`0.56 ms`（提速 `9.76x`）**！

### 坑 9：CPU 超大基组在 `B = 1` 下 `lax.scan` 转型开销倒挂（`5.0 ms -> 6.7 ms`）
- **现象**：初版 `build_cpu_chunked_scan_irred` 对所有 batch 都跑 `chunk_m = 4096` 的 `lax.scan` 并在反向里做 `e_blk.astype(float64).T @ gm_T`。在 `B = 4,096` 下快了 `13.6x`，但在 `B = 1` 单构型下 `FI_A4B4C2` 从 `5.04 ms` 慢到了 `6.67 ms`。
- **根因**：在 `B = 1` 时，`m_T` 形状是 `(4096, 1)`，既享受不到跨 `B` 的 SIMD，又白白把 `256,458 × 45` 个 `uint8` 转型成了 `92 MB` 的 `float64` 矩阵只为乘一个列向量！而实际上 `B = 1` 时即便 `130 万` 个单项式的平铺向量也只有 **`10.3 MB`**，根本不会 OOM！
- **解法**：在 `build_cpu_chunked_scan_irred` 内部按编译期静态 `B` 分流——当 `B == 1`（且 `M <= 2,097,152`）时直接走一维无分块连乘 + `indices_are_sorted=True` 的有序 `segment_sum` 与前后缀导数；当 `B > 1` 时才走 `(CHUNK_M, B)` batch-last SIMD `lax.scan`。改动后 Mac CPU 上 `FI_A4B4C2` `E+F(1)` 从 `6.67 ms` 降到 **`2.99 ms`（快 `2.47x`）**，`A10B8` `E+F(1)` 从 `93.6 ms` 暴降到 **`13.55 ms`（快 `10.07x`）**！

### 坑 10：`@custom_batching.custom_vmap` 在模型参数训练 `eqx.filter_value_and_grad` 与嵌套 `grad(vmap)` 下报错
- **现象**：在 GPU 测试中对 `model.get_energy` 直接调 `jax.grad` 时报错：`ValueError: Linearization failed to produce known values for all output primals`（因为 JAX `0.9.0` 引入了 `GradTracer`，且裸 `custom_vmap_call` 原语不支持未包 `custom_vjp` 的逆向微分；若 `grad` 套在 `vmap` 外层，`xyz` 还是 `BatchTracer` 包裹 `GradTracer` 的嵌套结构！）。
- **解法**：
  1. 实测发现 `get_energy` 在 GPU 上直接走不变量环本身就比 1-wave `segment_sum` 快 **`1.9x–5.4x`**，因此从 `linear_energy` 与 `PolynomialNeuralNetwork.get_energy` 中**彻底移除 `custom_vmap`**，使其成为 100% 纯粹可微的 JAX 表达式；
  2. 编写多层解包检测器 `has_ad_tracer(*arrays)`（递归剥离 `BatchTracer.val` 检查 `GradTracer / JVPTracer / LinearizeTracer`），当检测到对坐标或网络权重求高阶/参数导数时自动走纯可微环路径，并在 `test_inference_optimization.py` 中专门加入 `eqx.filter_value_and_grad` 能量+力联合训练损失回归测试。

### 坑 11：`@jax.custom_vjp` 不支持前向微分 `jax.jacfwd`，以及 `jax2onnx` 不认识 `pallas_call` / `custom_vmap_call`
- **现象**：
  1. 用户若调用 `jax.jacfwd(descriptor)(xyz)`（原版 `__main__` 示例用法），穿过 `@jax.custom_vjp` 会抛 `TypeError: can't apply forward-mode autodiff (jvp) to a custom_vjp function`。
  2. 调用 `jax2onnx.to_onnx(jax.vmap(nn.get_energy), [("B", 6, 3)])` 时，符号维度 `"B"` 是 `_DimExpr` 而非 `int`，且 `jax2onnx` 默认以 `float32` 追踪（哪怕模型以 `float64` 初始化），同时无法转换 `custom_vmap_call` 和 `pallas_call`。
- **解法**：
  1. `M_irr <= 8,192` 统一使用 `@jax.custom_jvp`（同时原生支持 `jvp/jacfwd`、`grad/vjp`、`hessian` 与 `jax2onnx`）；大基组额外维护一份纯 LAX `build_pure_lax_chunked_irred`，遇到 `JVPTracer` 或 `Hessian` 自动无缝切换。
  2. 阅读 `jax2onnx` 源码发现其在追踪期通过 `_activate_plugin_worlds()` 临时 monkeypatch 了 `eqx.nn.Linear.__call__`。我们在模块导入时保存原始函数指针 `_ORIG_EQX_LINEAR_CALL`，运行时仅用一次 **`O(1)` 指针相等判断 `is not`** + 维度 `isinstance(d, int)` 检查即可精准识别 ONNX/符号导出，自动切入纯 LAX 不变量环图并按输入 `dtype` 动态对齐权重精度——**不仅 `fp64` 模型能一键导出为动态 batch `fp32` ONNX，导出的 ONNX 图在 `onnxruntime` 中也同样享受不变量环化简后的 10 倍级加速！**

### 坑 12：评测与集群环境踩坑（Slurm 主机内存 cgroup 杀进程、`cudaMallocAsync` 异步队列堆积、Ada TF32）
1. **Slurm 默认主机内存 cgroup `SIGKILL`**：首次在集群跑 `A10B8`（130 万项）对比时进程被 `Killed (exit 137)` 且缓冲区无输出。排查 `slurmstepd` 日志确认为主机内存 OOM：原版 `PolynomialDescriptor(A10B8)` 在 Python 层构造 `1.98 亿` 个 `int` 对象峰值占 `~15 GB` 主机 RAM，超出了 `--cpus-per-task=4` 的默认 cgroup 内存配额。加上 `--mem=48G` 与 `PYTHONUNBUFFERED=1`（`python -u`）后彻底解决。
2. **`cudaMallocAsync` 异步流堆积假性 OOM**：当设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 时，JAX 使用 CUDA 流式异步分配器。若基准脚本对单次耗时 `> 100 ms`、单次临时显存 `> 1.2 GB` 的未优化原版在循环中连续异步入队 20 次而不等待，尚未执行的 20 个内核会把 24 GB 显存提前占满。在基准器中对单次 `>= 1.5 ms` 的大核自动每次 `block_until_ready()` 后，真实测量与显存行为完全稳定。
3. **Ada 架构 TF32 陷阱**：`RTX 4090` 在 `FP32` `dot_general` 下默认走 `TF32`（仅 10-bit 尾数，误差会放大到 `~10^{-2}`）。所有 `FP32` 对拍均显式开启 `jax.config.update("jax_default_matmul_precision", "highest")` 强制走标准 **IEEE-FP32**，实测能量/力相对误差稳定在 `10^{-7} ~ 10^{-5}`。

---

## 4. 第四阶段：最终三后端自适应架构设计

```text
                       Cartesian xyz: (..., N_atom, 3)
                                     │
                 ┌───────────────────┴───────────────────┐
                 │  ONNX / 符号维度导出 或 JVP 高阶导？   │
                 └─────────┬───────────────────┬─────────┘
                          Yes                  No
                           │                   │
                           ▼                   ▼
                  纯 LAX 不变量环图     平台与规模编译期自适应分流
                (100% 兼容 jax2onnx     ├── CPU:
                 与任意阶自动微分)      │    ├── M_irr <= 8192: @custom_jvp 零散射 BLAS 引擎
                                        │    └── M_irr >  8192: B=1 平铺有序归约 / B>1 (CHUNK_M, B) SIMD Scan
                                        └── GPU (CUDA):
                                             ├── M_irr >  4096: Pallas Triton 融合正向核 +
                                             │                  3D 多分片 Triton 反向 (FP64) / 分块 SGEMM 反向 (FP32)
                                             └── M_irr <= 4096:
                                                  ├── B*M < 单波前阈值 (E+F/Hess): 单趟 u-空间零环延迟快速路径
                                                  └── 其余所有单点与批处理: 不变量环 + 顶层权重预折叠 + y-空间解析导数
```

---

## 5. 第五阶段：子进程隔离端到端 Before-vs-After 基准数据总表

所有数据均通过独立子进程分别加载优化前原版快照（commit `a18c8cc`）与优化后代码实测得到，杜绝任何模块缓存干扰。

### 5.1 真实生产模型 `h3f3_jaxpip_network.eqx`（`RTX 4090`, `FP64`, `[10, 20]` PIP-NN）

| 评测项 | 优化前 (`a18c8cc`) | 优化后 | 加速比 / 改进 | 能量最大绝对误差 |
| :--- | :---: | :---: | :---: | :---: |
| `jax.vmap(get_energy)` (`B = 4,096`) | `126.56 ms` | **`1.59 ms`** | **79.64x** | `2.77e-13` |
| `jax.vmap(get_energy)` (`B = 30,000` 全尺寸 DMC) | `CUDA Scatter OOM 崩溃` | **`9.60 ms`** | **无需分块，单步 9.6 ms（等效 ~97x）** | `2.77e-13` |

---

### 5.2 本地 Mac CPU 全工作负载对比（`FP64`）

| 工作负载 | `CH4` (`208` PIPs, `3,003` 项) | `(HF)_3` (`739` PIPs, `15,504` 项) | `MOL_4_2_6` (`1,431` PIPs, `54,264` 项) |
| :--- | :---: | :---: | :---: |
| **数值误差 (`E / F / H`)** | `2.4e-15 / 6.7e-16 / 2.3e-14` | `1.1e-14 / 3.4e-15 / 3.6e-14` | `8.0e-14 / 4.5e-14 / 2.0e-13` |
| `Descriptor.__init__` | `708.80 -> 63.79 ms` (**11.11x**) | `1061.87 -> 97.16 ms` (**10.93x**) | `694.49 -> 400.25 ms` (**1.74x**) |
| `Descriptor (1)` | `70.65 -> 19.80 µs` (**3.57x**) | `241.80 -> 75.49 µs` (**3.20x**) | `1212.16 -> 189.40 µs` (**6.40x**) |
| `Descriptor vmap (4096)` | `54.11 -> 5.46 ms` (**9.91x**) | `545.44 -> 18.02 ms` (**30.26x**) | `10059.28 -> 61.66 ms` (**163.15x**) |
| `Linear E (1)` | `68.10 -> 28.83 µs` (**2.36x**) | `309.21 -> 26.54 µs` (**11.65x**) | `926.33 -> 61.59 µs` (**15.04x**) |
| `Linear E+F (1)` | `71.03 -> 24.04 µs` (**2.96x**) | `331.15 -> 91.18 µs` (**3.63x**) | `1885.32 -> 124.97 µs` (**15.09x**) |
| `Linear Hessian (1)` | `333.96 -> 120.60 µs` (**2.77x**) | `4912.62 -> 439.64 µs` (**11.17x**) | `8234.90 -> 910.18 µs` (**9.05x**) |
| `Linear E+F vmap (256)` | `3.87 -> 1.46 ms` (**2.65x**) | `23.25 -> 3.33 ms` (**6.99x**) | `103.75 -> 9.04 ms` (**11.48x**) |
| `Linear E vmap (4096)` | `118.59 -> 3.73 ms` (**31.82x**) | `349.17 -> 10.97 ms` (**31.83x**) | `5346.95 -> 21.83 ms` (**244.92x**) |
| `PIP-NN E (1)` | `128.65 -> 22.31 µs` (**5.77x**) | `303.94 -> 34.15 µs` (**8.90x**) | `734.34 -> 75.28 µs` (**9.76x**) |
| `PIP-NN E+F (1)` | `85.27 -> 23.54 µs` (**3.62x**) | `365.89 -> 61.31 µs` (**5.97x**) | `1184.09 -> 168.15 µs` (**7.04x**) |
| `PIP-NN Hessian (1)` | `690.82 -> 130.38 µs` (**5.30x**) | `6351.34 -> 676.22 µs` (**9.39x**) | `9860.89 -> 1171.82 µs` (**8.42x**) |
| `PIP-NN E+F vmap (256)` | `6.06 -> 1.67 ms` (**3.62x**) | `20.84 -> 5.17 ms` (**4.03x**) | `48.89 -> 10.28 ms` (**4.76x**) |
| `PIP-NN E vmap (4096)` | `52.88 -> 3.61 ms` (**14.64x**) | `499.27 -> 20.58 ms` (**24.26x**) | `1874.46 -> 26.69 ms` (**70.24x**) |
| `ASE Calculator E+F (1)` | `834.10 -> 189.40 µs` (**4.40x**) | `1979.48 -> 237.05 µs` (**8.35x**) | `3099.01 -> 302.04 µs` (**10.26x**) |

---

### 5.3 远程 `RTX 4090` GPU 全工作负载对比（`FP64`）

| 工作负载 | `CH4` (`3,003` 项) | `(HF)_3` (`15,504` 项) | `MOL_4_2_6` (`54,264` 项) |
| :--- | :---: | :---: | :---: |
| **数值误差 (`E / F / H`)** | `1.1e-15 / 2.3e-16 / 1.2e-14` | `4.7e-15 / 6.4e-16 / 4.5e-15` | `1.6e-13 / 1.5e-14 / 1.6e-13` |
| `Descriptor.__init__` | `411.41 -> 46.24 ms` (**8.90x**) | `74.44 -> 33.42 ms` (**2.23x**) | `298.01 -> 245.34 ms` (**1.21x**) |
| `Descriptor (1)` | `53.49 -> 18.72 µs` (**2.86x**) | `68.54 -> 31.58 µs` (**2.17x**) | `173.41 -> 45.35 µs` (**3.82x**) |
| `Descriptor vmap (4096)` | `13.96 -> 0.39 ms` (**36.02x**) | `124.13 -> 3.49 ms` (**35.62x**) | `533.19 -> 13.93 ms` (**38.28x**) |
| `Linear E (1)` | `51.71 -> 16.39 µs` (**3.15x**) | `69.38 -> 84.43 µs` (`0.82x`) | `172.15 -> 32.08 µs` (**5.37x**) |
| `Linear E+F (1)` | `22.06 -> 16.37 µs` (**1.35x**) | `18.03 -> 26.11 µs` (`0.69x`) | `27.29 -> 26.80 µs` (**1.02x**) |
| `Linear Hessian (1)` | `158.96 -> 172.11 µs` (`0.92x`) | `133.41 -> 147.48 µs` (`0.90x`) | `243.93 -> 227.47 µs` (**1.07x**) |
| `Linear E+F vmap (256)` | `0.16 -> 0.16 ms` (`0.98x`) | `0.68 -> 0.36 ms` (**1.86x**) | `2.30 -> 1.05 ms` (**2.20x**) |
| `Linear E vmap (4096)` | `13.86 -> 0.25 ms` (**54.88x**) | `124.18 -> 1.40 ms` (**88.68x**) | `532.98 -> 3.40 ms` (**156.83x**) |
| `PIP-NN E (1)` | `55.31 -> 22.85 µs` (**2.42x**) | `73.46 -> 38.04 µs` (**1.93x**) | `175.76 -> 39.24 µs` (**4.48x**) |
| `PIP-NN E+F (1)` | `29.16 -> 32.60 µs` (`0.89x`) | `31.57 -> 37.53 µs` (`0.84x`) | `52.54 -> 46.13 µs` (**1.14x**) |
| `PIP-NN Hessian (1)` | `248.67 -> 263.34 µs` (`0.94x`) | `369.66 -> 265.84 µs` (**1.39x**) | `384.04 -> 348.41 µs` (**1.10x**) |
| `PIP-NN E+F vmap (256)` | `0.24 -> 0.27 ms` (`0.90x`) | `0.77 -> 0.52 ms` (**1.50x**) | `2.40 -> 1.38 ms` (**1.75x**) |
| `PIP-NN E vmap (4096)` | `13.85 -> 0.34 ms` (**40.60x**) | `124.88 -> 1.83 ms` (**68.13x**) | `534.29 -> 4.33 ms` (**123.41x**) |
| `ASE Calculator E+F (1)` | `308.06 -> 254.98 µs` (**1.21x**) | `311.63 -> 258.31 µs` (**1.21x**) | `330.36 -> 270.61 µs` (**1.22x**) |

---

### 5.4 远程 `RTX 4090` GPU 全工作负载对比（`IEEE-FP32 highest`，关闭 TF32）

| 工作负载 | `CH4` (`3,003` 项) | `(HF)_3` (`15,504` 项) | `MOL_4_2_6` (`54,264` 项) |
| :--- | :---: | :---: | :---: |
| **数值误差 (`E / F / H`)** | `4.1e-6 / 1.8e-7 / 1.3e-5` | `2.7e-5 / 2.1e-6 / 6.0e-6` | `1.5e-4 / 2.7e-6 / 1.9e-5` |
| `Descriptor vmap (4096)` | `3.89 -> 0.08 ms` (**48.84x**) | `34.14 -> 0.19 ms` (**175.95x**) | `171.93 -> 0.59 ms` (**291.02x**) |
| `Linear E+F (1)` | `15.11 -> 12.58 µs` (**1.20x**) | `14.79 -> 12.75 µs` (**1.16x**) | `18.95 -> 12.87 µs` (**1.47x**) |
| `Linear Hessian (1)` | `44.55 -> 31.76 µs` (**1.40x**) | `24.33 -> 27.58 µs` (`0.88x`) | `33.71 -> 36.65 µs` (`0.92x`) |
| `Linear E+F vmap (256)` | `0.08 -> 0.02 ms` (**3.21x**) | `0.05 -> 0.04 ms` (**1.27x**) | `0.23 -> 0.20 ms` (**1.18x**) |
| `Linear E vmap (4096)` | `3.76 -> 0.06 ms` (**63.73x**) | `34.13 -> 0.10 ms` (**344.06x**) | `172.32 -> 0.25 ms` (**699.93x**) |
| `PIP-NN E+F (1)` | `18.93 -> 18.11 µs` (**1.05x**) | `19.21 -> 22.85 µs` (`0.84x`) | `25.20 -> 21.59 µs` (**1.17x**) |
| `PIP-NN Hessian (1)` | `74.11 -> 62.18 µs` (**1.19x**) | `80.76 -> 70.47 µs` (**1.15x**) | `98.75 -> 96.26 µs` (**1.03x**) |
| `PIP-NN E+F vmap (256)` | `0.12 -> 0.08 ms` (**1.57x**) | `0.09 -> 0.09 ms` (`0.94x`) | `0.27 -> 0.26 ms` (**1.02x**) |
| `PIP-NN E vmap (4096)` | `3.87 -> 0.08 ms` (**46.50x**) | `34.03 -> 0.17 ms` (**200.95x**) | `172.06 -> 0.38 ms` (**447.93x**) |
| `ASE Calculator E+F (1)` | `298.34 -> 251.14 µs` (**1.19x**) | `298.06 -> 255.39 µs` (**1.17x**) | `302.56 -> 255.29 µs` (**1.19x**) |

> 注：`(HF)_3` 在 `IEEE-FP32` 下 `Linear E vmap(4096)` 仅需 **`0.10 ms`**，折合单张 `RTX 4090` 吞吐高达 **`4.1 × 10^7` 构型/秒**；`MOL_4_2_6`（5.4 万单项式）`Linear E vmap(4096)` 仅需 **`0.25 ms`**（加速 **`700x`**）。

---

### 5.5 `JaxPIP-Basis-Library` 超大 PIP / FI 基组对比（`25.6 万` ～ `129.7 万` 单项式）

| 超大基组 | 评测项 | Mac CPU (`FP64`) | `RTX 4090` (`FP64` Pallas) | `RTX 4090` (`IEEE-FP32` Pallas) |
| :--- | :--- | :---: | :---: | :---: |
| **`FI_A4B4C2`**<br>(10 原子, `1,547` FIs,<br>`256,458` 项) | `Init`<br>`Linear E+F (1)`<br>`Linear E+F vmap (256)`<br>`Linear E vmap (4096)`<br>`|ΔE_1|` | `6.28 -> 0.43 s` (**14.56x**)<br>`7.39 -> 2.99 ms` (**2.47x**)<br>`180.78 -> 256.74 ms`<br>`7.30 -> 0.96 s` (**7.56x**)<br>`6.66e-16` | `3.00 -> 0.34 s` (**8.94x**)<br>`0.50 -> 0.09 ms` (**5.38x**)<br>`18.67 -> 7.84 ms` (**2.38x**)<br>`2580.9 -> 25.10 ms` (**102.83x**)<br>`1.11e-16` | `3.29 -> 0.37 s` (**9.01x**)<br>`0.07 -> 0.05 ms` (**1.35x**)<br>`2.12 -> 1.74 ms` (**1.22x**)<br>`743.45 -> 3.98 ms` (**186.73x**)<br>`1.19e-07` |
| **`MOL_6_2_1_5`**<br>(9 原子, `3,234` PIPs,<br>`749,398` 项 $\to$ `66,919` 不可约项) | `Init`<br>`Linear E+F (1)`<br>`Linear E+F vmap (256)`<br>`Linear E vmap (4096)`<br>`|ΔE_1|` | `10.59 -> 1.37 s` (**7.71x**)<br>`18.81 -> 1.34 ms` (**14.05x**)<br>`419.68 -> 25.58 ms` (**16.41x**)<br>`>24GB OOM -> 151.19 ms`<br>`2.88e-14` | `6.78 -> 0.93 s` (**7.30x**)<br>`1.69 -> 0.14 ms` (**11.78x**)<br>`51.46 -> 3.34 ms` (**15.42x**)<br>`>24GB OOM -> 9.88 ms`<br>`1.33e-14` | `6.43 -> 0.93 s` (**6.90x**)<br>`0.29 -> 0.08 ms` (**3.80x**)<br>`5.43 -> 0.56 ms` (**9.76x**)<br>`>24GB OOM -> 1.56 ms`<br>`5.25e-06` |
| **`A10B8`**<br>(18 原子, `179` FIs,<br>**`1,296,935` 项**) | `Init`<br>`Linear E+F (1)`<br>`Linear E+F vmap (256)`<br>`Linear E vmap (4096)`<br>`|ΔE_1|` | `143.65 -> 5.44 s` (**26.40x**)<br>`136.36 -> 13.55 ms` (**10.07x**)<br>`1467.1 -> 753.45 ms` (**1.95x**)<br>`>24GB OOM -> 1893.5 ms`<br>`3.55e-15` | `45.50 -> 4.24 s` (**10.74x**)<br>`4.58 -> 0.17 ms` (**26.43x**)<br>`214.35 -> 28.46 ms` (**7.53x**)<br>`>24GB OOM -> 76.85 ms`<br>`5.33e-15` | `42.25 -> 3.97 s` (**10.65x**)<br>`0.82 -> 0.12 ms` (**6.72x**)<br>`11.74 -> 18.81 ms`<br>`>24GB OOM -> 12.60 ms`<br>`1.53e-05` |

---

## 6. 第六阶段：代码改动清单与测试覆盖

### 6.1 文件改动一览
- **`jaxpip/descriptor/_plan.py`（新增）**：
  - `_select_pivots_sparse`：纯 NumPy 稀疏列优先级高斯消元；
  - `_extract_factors_fast`：向量化提取 `(max_deg, M)` 1-based 因子索引表；
  - `PallasOrbitEvaluator`：`pl.pallas_call(..., backend="triton")` 融合轨道正向核 + 3D 多分片无跨 SM 冲突反向核 + `FP32` 零原子分块 `cuBLAS SGEMM` 反向；
  - `build_xla_scatter_free_irred`：基于欧拉算子恒等式的 `@jax.custom_jvp` 无 `scatter_add` 引擎；
  - `build_cpu_chunked_scan_irred` & `build_pure_lax_chunked_irred`：CPU 大基组内存有界流式引擎与高阶导/ONNX 纯 LAX 回退引擎；
  - `CompiledBasisPlan`：重复轨道去重、不变量环编译、顶层权重折叠、GPU 单波前分流、$y/u$ 空间解析力与单趟 `(E, F, H)` 解析 Hessian。
- **`jaxpip/descriptor/polynomial_descriptor.py`（修改）**：
  - 接入 `CompiledBasisPlan`，并将 `.basis_matrix`（`uint8`）、`.poly_seg_ids`（`int32`）与 `._kernel` 保留为惰性缓存 `@property`。
- **`jaxpip/model/linear.py`（修改）**：
  - 保持 `eqx.Module` 序列化字段 100% 不变；路由 `get_energy`、`get_energy_and_forces`、`get_hessian` 与 `_get_energy_forces_and_hessian` 到编译计划。
- **`jaxpip/model/network.py`（修改）**：
  - 保持 `FeatureScaler` 与 `PolynomialNeuralNetwork` 的 `eqx.Module` 叶子结构 100% 不变；`rescale_p` 改为批外预除 FMA；首层权重接入顶层读出折叠与解析链式法则力/Hessian，并在 `jax2onnx` 追踪时自动走原生 `eqx.nn.Linear` 图。
- **`jaxpip/interface/calculator.py`（修改）**：
  - `@eqx.filter_jit` 升级为 `@jax.jit` + 预计算单位缩放系数；请求 `"hessian"` 时单趟联合计算 `(energy, forces, hessian)`。
- **`test/test_inference_optimization.py`（新增）**：
  - 覆盖 `morse` / `reciprocal` 不变量环与解析力/解析 Hessian 精度、`eqx.filter_value_and_grad` 参数训练求导、重复轨道基组精确去重、`.basis_matrix` 惰性属性与 `jax.jacfwd` 前向微分、分块 `cpu_scan` 一致性、ASE `JaxPIPCalculator` 单位换算与联合 Hessian、以及 `jax2onnx` + `onnxruntime` 动态 batch 导出一致性。

### 6.2 验证命令
```bash
# 本地全量测试（44 passed，含 jax2onnx + onnxruntime 动态 batch 测试）
PYTHONPATH=. pytest test -q
```
