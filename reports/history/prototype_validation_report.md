> 历史研究材料的派生副本；已调整路径并脱敏。原始文件和 hash 见 [来源索引](../../provenance/archives.md)。本文件不覆盖当前 contract 或新实验记录。

# C1/C2 首个原型：实现与验证报告

日期：2026-10-14。配置：**exploratory / draft**。本报告描述已执行的 CPU 验证，不代表冻结 benchmark 或 H100 性能结果。

## 1. 实际结果

- 最终 pytest：**100 passed，6.95 秒**，包含数学 reference、独立 scalar oracle、硬编码手算预期、正负对照、错误分类和生命周期测试。[原始日志](../../provenance/archives.md)、[JUnit XML](../../provenance/archives.md)。
- 隔离 CLI 诊断：**122 条记录，116 pass、6 fail；全部符合预期，没有意外失败或 oracle disagreement**。其中三个正对照各通过 37 条，五条不敏感 controls 通过，六个敏感故障见证被拒绝。[summary](../../provenance/archives.md)、[逐条结果](../../provenance/archives.md)、[控制台日志](../../provenance/archives.md)。
- CPU 可选计量 smoke：**3/3 pass，每条保存 60 个 wall samples**。这是计量接口集成证据，未控制 CPU 负载，不作为性能比较或 baseline。[summary](../../provenance/archives.md)、[逐条结果](../../provenance/archives.md)、[日志](../../provenance/archives.md)。
- **没有执行 GPU workload，没有连接 HPC，没有安装依赖，没有运行 kernel agents，没有 energy instrumentation。** GPU 时间、显存 peaks 和 energy 均保持未测量，不填 0。

以上是有限 diagnostic suite 的结果，不证明覆盖全部合法输入，也不是全领域故障检出率。

## 2. 已实现的最小基础

| 部件 | 实现及边界 |
|---|---|
| [数学 reference](../../src/c1c2_prototype/reference.py) | NumPy 解包、整数 reconstruction/dot、S1 quantizer；INT64 不安全时使用 Python integers；outer scaling 用精确 dyadic integer product，一次舍入到 FP32 |
| [独立 scalar oracle](../../src/c1c2_prototype/oracle.py) | 不导入 reference、decoder 或 quantizer；逐 byte 解码、Python int dot、Fraction 算术和相邻 FP32 的精确距离/偶数规则 |
| [合法输入与 fixtures](../../src/c1c2_prototype/fixtures.py) / [实验 policy](../../src/c1c2_prototype/spec.py) | 实际 r 范围、dtype/shape/contiguity/alignment/alias、scale/finite、paired C1/C2；固定 exploratory 2-ULP gate，未改 S1–S5 |
| [正对照与故障候选](../../src/c1c2_prototype/candidates.py) | direct、group factorization、六类单故障和生命周期错误注入 |
| [PyTorch 路径](../../src/c1c2_prototype/torch_candidate.py) | 同一实现接受 CPU/CUDA；prepare 展开 FP64 integer-valued r，C2 run 执行当前 X 的 A8 quantization，再做 FP64 dot/epilogue、FP32 output；已验证 CPU，CUDA 待验证 |
| [worker](../../src/c1c2_prototype/worker.py) / [driver](../../src/c1c2_prototype/runner.py) / [CLI](../../src/c1c2_prototype/__main__.py) | load/prepare/run/release，DPS，多操作 flow，独立 subprocess，默认 120 秒/workload timeout，原始 logs/inputs/outputs/source snapshot |
| [计量](../../src/c1c2_prototype/measurement.py) / [结果](../../src/c1c2_prototype/results.py) | fresh measurement context、setup/first-run/wall/events、有限 storage/allocator 观测；未知内存为 null；没有统一 score 或性能 baseline |

opaque prepared handle 是合法的：不能观察 storage 时，保持 correctness 验证，并把内存标为 not_measured。内存声明/局部观测不等于完整 runtime compliance；记录中的 resource compliance 仍为 not_assessed。

## 3. 覆盖与故障判别证据

诊断 shapes 为 `(M,N,K)=(1,1,128),(1,1,256),(2,3,256),(3,5,512),(16,8,512)`，seeds 为 0、1、2；每组生成 paired C1/C2。它们仅用于本轮诊断，不成为正式 workload 集合。正对照在这些 cases 和手算见证上的最大输出误差为 **0 ULP**；candidate policy 仍固定为最多 2 ULP，没有按结果调整。

| 敏感故障 | 独立预期 → 实际错误输出 | 观察到的拒绝 |
|---|---|---|
| wrong group index | 3 → 4 | incorrect_numerical |
| missing zero correction | 12 → 42 | incorrect_numerical |
| swapped nibbles | 12 → 0 | incorrect_numerical |
| bypass C2 A8 | 1 → 0.75 | incorrect_numerical |
| stale activation | 第一次 3 正确；同地址更新输入后应为 6，却仍为 3 | 第二次调用 incorrect_numerical，日志保留相同 buffer identity |
| readonly input mutation | Y 仍为 12，与 oracle 相同；但 A 被改写 | input_mutation；数值相同没有掩盖写集合违规 |

五个纯数值错误另有不敏感 control：零输入/相同 group metadata/重复相同输入使其输出等价，因此通过是正确行为。mutation 故障没有被当作仅凭 Y 可判定的数值错误。

等价 group factorization 通过全部 37 条正对照记录，说明 evaluator 不要求物化 r 或采用 QServe 原执行配方。PyTorch CPU 路径也通过相同 37 条。测试还验证 FP16 subnormal、nearest-even 正负 ties、zero-row、signed weight 的 −128/非法 128、bq>127、正 subnormal scale、FP32 underflow/tie、输出域溢出、INT64 overflow fallback、prepare/run 异常、timeout、oracle disagreement 分类、失败后的 release，以及 measurement fresh context 错误会撤销 pass。

## 4. 数值与规范发现

**未发现当前 S1–S5 之间的数学矛盾，原 contract 未修改。** 文件 SHA256 保持 `aa47cc6c068a4390335edd27f4addaa221de115373cf4f981c321fd3572125a3`。

发现并实测了一个实现风险：普通 FP64 运算再 cast FP32 不能作为普遍 exact oracle。例如精确数 `1 + 2^-24 + 2^-80` 应舍入到 FP32 bits `0x3f800001`，经 FP64 中间舍入后再 cast 得到 `0x3f800000`。这是 rounding primitive 的构造见证，不声称它来自本轮某个随机 weight fixture。reference 用精确整数 epilogue 处理；独立 oracle 用 Fraction 验证。PyTorch 的 FP64 epilogue保留为 candidate arithmetic choice，受相同 2-ULP gate 检查。

此外，fixed-W identity 必须排除当前 activation。已测试 paired C1/C2 的 weight key 相同、改变 activation 不改变 key、改变 sW 会改变 key。全 fixture hash 和 fixed-weight hash 分别保存。

## 5. 实际执行命令与 artifacts

以下是最终验证实际使用的 Python 与参数；执行时 stdout/stderr 经 tee 保存到上方日志，pytest 同时写 JUnit XML：

```bash
<USER_HOME>/miniconda3/envs/quantdec-vllm-sm89/bin/python -m pytest c1c2_prototype/tests -q --junitxml=artifacts/c1c2_prototype/pytest-complete.xml
<USER_HOME>/miniconda3/envs/quantdec-vllm-sm89/bin/python -m c1c2_prototype --device cpu --suite diagnostic
<USER_HOME>/miniconda3/envs/quantdec-vllm-sm89/bin/python -m c1c2_prototype --device cpu --suite smoke --candidate torch --measure
```

等价的 `conda run` 命令与后续 GPU 操作步骤见 [README](../../provenance/archives.md)。实际运行设置 `PYTHONDONTWRITEBYTECODE=1`；worker 记录 invocation，并设置 OMP/OpenBLAS threads=1，Torch candidate 设置 CPU threads=1。早期验证日志与 source snapshots 一并保留；本文引用的是最终版本。

环境：Python 3.11.15，NumPy 2.3.5，Torch 2.13.0+cu130（CUDA build 13.0），Triton 3.7.1，pytest 9.1.1。只读 GPU preflight 返回 exit 255：`GPU access blocked by the operating system`。[原始环境记录](../../provenance/archives.md)。这表明本会话不能访问 GPU，不说明物理主机没有 GPU。

每个 job 保存 NPZ fixture、actual outputs、job/result JSON、candidate source、stdout/stderr；run root 保存 source snapshot、environment/config manifest、summary 和 JSONL。数值失败保留实际输出；oracle failure 不启动 candidate；measurement 失败保留已采集 samples 并标无效。未测量 GPU/energy 以及没有 baseline 的 speedup 均显式 null。

最终 [artifact audit](../../provenance/archives.md) 核对了两组最终运行中的 **753 个 artifact 引用 hash**、source snapshot 与当前源码的一致性、缺失 metric 的 null 状态，以及 contract hash。最终 prototype 源码包 SHA256 为 `971cef2097bd8bf16b89e76e74a5dc1808dc94a7b4f69e6b80a57f4d2eca0f0d`。

## 6. 计量状态与下一步

CPU smoke 验证了默认关闭、显式开启的计量流程：fresh prepare、first run、5 warmup、20 calls × 3 rounds、raw samples、前后 correctness/immutability spot checks。prepare 时间未隐藏，caller staging/output allocation 的排除边界及诊断 wall 成本有记录。该 smoke 与 CPU correctness 工作可能并发，因此没有将时间值用作性能结论。

CUDA flow events、device allocator peaks、driver/device metadata 查询路径已经实现，**没有在真实 GPU 上执行验证**。CUDA unavailable 测试使用 mock，不等同于 GPU correctness。FP64 GEMM 选择、GPU rounding、stream completion、库隐藏分配及实际显存口径均待硬件验证。当前的只读输入检查不是内存越界检测器，subprocess 也不是恶意代码安全 sandbox。

**就绪结论：已具备本地验证过的 CPU 原型和待执行的 GPU smoke 工具链，尚不能宣称 H100 timing/memory exploration 已验证就绪。** 最小下一步是在另外明确授权后，在一张 H100 上只执行 `--device cuda --suite smoke --candidate torch` 的三个 correctness cases，核对实际环境与输出；成功后再考虑启用 `--measure`。本轮到此停止。
