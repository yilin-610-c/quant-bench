# FP8 激活量化题卡（候选草案）

**状态**：DRAFT（待用户批准）　**日期**：2026-11-24　**依据**：[D 调研](../research/survey_2026-11/D_fp8.md)

## 1. 来源与边界

- **论文**：DeepSeek-V3 (arXiv:2412.19437v2) §3.3 Training Infrastructure。明确写道："we calculate the maximum absolute value online ... Based on it, we derive the scaling factor"，"block scaling with a granularity of 1×128 for activations and 128×128 for weights"，"integral power of 2" for part of the scales，以及 K=4096 时的 ~2% 相对误差。
- **参考实现**：vLLM Triton `per_token_group_quant_fp8`（若它用 fp32 scale；[commit a3c83ff](https://github.com/vllm-project/vllm/commit/a3c83ff2fd050bc6392260d6e84ee1150f238f26) 2026-11-24搜索所得，未固定核对）；ml_dtypes.float8_e4m3fn 作为 NumPy 层面的参考转换。
- **被测部分**：**只测激活量化器**（BF16/FP32 → e4m3 codes + fp32 scales），不测 GEMM。省略了权重量化、GEMM kernel、模型质量评测、离线校准。
- **差别**：真实系统中 scale 可能是 2 的幂（UE8M0），也可能是 fp32 的 `amax/448`；本题卡**先按 2 的幂模式设计（路 1，最简单）**，这样 `x/s` 在 fp32 里精确，codes 可以逐位比较。

**已有 benchmark 覆盖**：TritonBench `fp8_fused_quant_gemm_rowwise` 包含激活量化，但只考 per-row（整行共享一个 scale），没有考细粒度 per-token-group；而且它**不检查 codes 或 scales**，只检查 GEMM 输出（rtol=5e-2）。**本题填补"生成量化表示"的空白（和 [A §8](../research/survey_2026-11/A_benchmarks.md) 一致）。**

## 2. 接口与合法域

- **输入**：X ∈ ℝ^(M×K)，dtype 为 BF16 或 FP32（待定，BF16 更接近真实）。
- **输出**：
  - codes ∈ {0,1,...,255}^(M×K)，存储为 uint8，每个元素是一个 e4m3fn 值的二进制编码；
  - scales ∈ ℝ^(M×G)，dtype 为 FP32，G = ⌈K/128⌉。
- **shape 约束**：M、K 任意正整数；不要求 K 是 128 的倍数（尾部 group 可以 <128 个元素）。
- **合法域**：X 的每个元素在 fp32/bf16 可表示范围内；不排除 subnormal、±0、全零行。
- **压力测试**（域外，不计入主判定）：极大的 X（接近 fp32 上限）、subnormal 行。

## 3. 数学语义

**量化公式**（路 1，2 的幂 scale）：

对第 i 行第 g 组（g = 0, 1, ..., G−1）：
```
amax[i,g] = max_{k ∈ group_g} |X[i,k]|
e = ⌈log₂(amax[i,g])⌉ − 8     （e4m3 的 emax = 8）
scales[i,g] = 2^e              （如果 amax=0 则 scales=1）
codes[i,k] = RN_e4m3( X[i,k] / scales[i,g] )
```

其中 `RN_e4m3` 表示：先在 fp32 里做除法（此时商精确可表示，因为 scale 是 2 的幂），再 round-to-nearest-ties-to-even 到最接近的 e4m3fn 值，饱和到 [−448, 448]，NaN→NaN (0x7F)。

**L3 固定约定**：
- Group 大小 128；尾部不足 128 时单独成组。
- 全零 group：scales=1，codes=0。
- Tie 规则：RNE（和 IEEE 754 一致，PTX `cvt.rn` 和 Triton `fp_downcast_rounding="rtne"` 都支持）。
- scale 的 2 的幂取整：按上面的 `e = ⌈log₂(amax)⌉ − 8` 公式，用 NumPy float32 计算。

**实现自由**：
- 可以融合、向量化、用 warp-level 操作；
- 可以在 group 内用任意归约顺序找 amax（只要结果正确）；
- 可以预先计算 scales 再量化，也可以边算 scales 边量化。

**可执行参考代码**（ml_dtypes 的 e4m3 转换**待验证**）：

```python
import numpy as np
import ml_dtypes  # pip install ml_dtypes

def fp8_quant_ref(X: np.ndarray, group_size=128) -> tuple[np.ndarray, np.ndarray]:
    """X shape (M, K), dtype float32 or bfloat16 → (codes uint8, scales float32)."""
    M, K = X.shape
    G = (K + group_size - 1) // group_size
    codes = np.empty((M, K), dtype=np.uint8)
    scales = np.empty((M, G), dtype=np.float32)
    
    for i in range(M):
        for g in range(G):
            start, end = g * group_size, min((g+1)*group_size, K)
            group = X[i, start:end]
            amax = np.abs(group).max()
            if amax == 0:
                scales[i, g] = 1.0
                codes[i, start:end] = 0
            else:
                e = int(np.ceil(np.log2(amax))) - 8
                s = 2.0 ** e
                scales[i, g] = s
                # 除法在 fp32 里精确；ml_dtypes 的转换要验证是否 RNE + 饱和
                codes[i, start:end] = (group / s).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return codes, scales
```

## 4. 数值验收

**路 1（2 的幂 scale，本题卡采用）**：
- **scales 必须逐位一致**（都是 2 的幂，可以用 `(s & (s-1)) == 0 and s > 0` 检查，或者直接比较 float32 位模式）。
- **codes 必须逐位一致**，除了恰好落在 e4m3 两个相邻值的正中点（tie）的位置。Tie 检查用专门构造的见证输入（amax = 448·2^e，让某个 X 值恰好等于 (2n+1)·2^(e−4)），只在这些见证上允许相邻的两个 e4m3 码，其余输入必须完全一致。

**选择理由**：2 的幂 scale 让除法在 fp32 里精确，消除了"倒数乘 vs 真除法"的歧义。这是判定最简单、最确定的方案，符合 DeepSeek-V3 要求的 "integral power of 2"，也让 codes 可以精确比较（只差 tie 规则）。

**未采用的路 2**：如果改用 `amax/448` 的通用 fp32 scale，codes 要按"每个元素 ≤1 e4m3 ULP，且有差异的元素 <0.05%"判定（vLLM #46944），scales 允许 fp32 ULP 级差异。这种方案更接近通用实现，但判定更复杂，可以作为将来的变体。

## 5. 测试矩阵

- **语义见证**（小形状，精确核对）：
  - 单 group（K=128）：常量、随机、全零行、单个 outlier；
  - 多 group（K=256）：各组 amax 拉开几个数量级；
  - 尾部（K=100、K=200）：最后一组 <128；
  - Tie 见证：amax = 448·2^e，X 中某些值恰好等于 (2n+1)·2^(e−4)，检查两个相邻 e4m3 码都可接受。
- **特征覆盖**：
  - 形状网格：M ∈ {1, 16, 64, 256}，K ∈ {128, 256, 512, 1024, 4096, 8192}，覆盖分派分支；
  - 边界值：X 的某些行接近 ±448·256（e4m3 的上限乘以最大 scale），某些行是 subnormal。
- **代表性测试**（真实规模）：M ∈ {1, 32, 64}（batch size），K ∈ {4096, 8192}（hidden dim）；X 用 randn 生成，每行的 amax 覆盖几个数量级。
- **压力测试**（不计入主判定）：极大的 X、全 subnormal 行。

## 6. 性能、baseline 与成本

- **代表性形状**：(M=32, K=4096)、(M=64, K=8192)。
- **prepare 和 run**：本题只有 run（量化本身），prepare 为空。
- **SOL 公式**：`(M·K·C_quant) / time`，其中 C_quant 是每元素的量化成本（找 amax + 除法 + 转 fp8，粗估约 10–20 FLOPs 等效）；或者直接用 `(M·K) / time` 作为吞吐量。待与 vLLM baseline 比较后确定。
- **Baseline**：vLLM Triton `per_token_group_quant_fp8`（如果它用 fp32 scale；要先核对它的 scale 模式，可能需要改参数或包装）。如果它用的不是 2 的幂，就自己写一个 Triton kernel 作为 baseline。
- **工程成本**：
  - reference/oracle：中等（要验证 ml_dtypes 的 e4m3 转换是否真的 RNE + 饱和；如果不是，就用 NumPy 模拟 e4m3 的查表）；
  - 测试 fixtures：低（shape 和边界值都直接生成）；
  - Baseline：中等（要核对 vLLM 或自己写）。
- **主要风险**：
  - ml_dtypes 的 float8_e4m3fn 转换可能不是 RNE，或者 NaN 处理不同，需要先验证；
  - vLLM 的 scale 可能不是 2 的幂，需要核对或修改；
  - Triton 在不同 GPU 上的双重舍入问题（sm_89 vs sm_90，D §3）——本题只在 H100 上测，不受影响。

**会触发升版本的条件**：改动 scale 公式、group 大小、tie 规则、全零 group 约定、合法域（例如排除 subnormal）。

---

**待办**（题卡获批前必须完成）：
1. 验证 ml_dtypes.float8_e4m3fn 的转换是否按 RNE + 饱和；如果不是，改用 NumPy 查表模拟。
2. 核对 vLLM `per_token_group_quant_fp8` 的 scale 模式（固定 commit），确认它是否可以配置成 2 的幂；如果不行，自己写一个 Triton baseline。
3. 把"2 的幂 scale"的数学推导（为什么 `x/s` 在 fp32 里精确）写成一页附录。
