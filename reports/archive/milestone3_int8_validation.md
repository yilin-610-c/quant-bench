# Milestone 3：H100 INT8 路径与双策略验证

日期：2026-10-15。状态：**所列输入范围内 GPU correctness 通过；exploratory，尚无可信 latency/memory 比较**。

## 实现与版本

从 GitHub main `e5cba20adc37291f0d5c3a85f91af3cbe6a365ef` 的干净状态创建 `milestone-3-int8-baseline`。起点的 [CPU CI 成功](https://github.com/yilin-610-c/quant-bench/actions/runs/38673402335)；本分支的新增改动完成下述实际测试，不将起点 CI 当作新分支 CI。contract、S1–S5、固定 2-ULP policy、oracle、reference、既有 fixtures、FP64 Torch candidate 与历史 evidence 清单均保持原 hash。

新增 [共享计算模块](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/int8_ops.py) 和 [两个 candidate](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/src/c1c2_prototype/int8_candidate.py)：

| 路径 | prepare | 每次 run |
|---|---|---|
| `int8_online` | 借用只读 canonical packed W4/metadata，复制 FP64 outer scale | INT16 中计算 `b(q-z)`，生成 contiguous INT8 B，量化/消费本次 activation，padding，INT8 GEMM，epilogue |
| `int8_expanded` | 用同一重建函数生成 INT8 B，复制同样的 outer scale | 复用 B；其余计算与 online 相同 |

二者保留 `prepare → run → release` 和 DPS 输出，允许多 kernel flow。C2 用 FP32 tensor/tensor division 生成 scale 和 quotient；C1 不重新量化 A/sA。M 内部补到至少 32、N 补到 8 的倍数，补零与输出裁剪属于 run，不限制外部 M/N。G/K 合法域未变。

GEMM 使用 `torch._int_mm`；输入 INT8、输出 INT32，随后 FP64 outer scaling、FP32 输出。没有浮点 GEMM fallback，也没有实现 compressed-W4 fused consumer。FP64 epilogue 是候选数值实现，仍受独立 oracle gate 检查，不替代 S5 exact oracle。保守支持条件 `16256K ≤ INT32_MAX`；整除 128 的 K 最大支持 132096。超界按 `unsupported_backend` 分类，不把合法 task 输入判成非法。

## H100 实际执行

使用本轮明确授权的直连方式，单卡、同 UUID、串行执行。初次选卡及第二阶段执行前检查空闲；没有后台等待、重新选卡、安装依赖或修改环境。三次验证进程分别耗时 11.818 秒、4.407 秒、256.751 秒，累计 **272.975 秒 / 1800 秒预算**。这些是包含 import、CPU oracle 和后处理的进程墙钟，不是 GPU latency。实际 UUID、主机、命令及时间戳仅保存在 ignored artifacts。

实际环境为 H100 80GB HBM3、Python 3.10.16、PyTorch 2.11.0+cu128、CUDA build 12.8、NumPy 1.26.4、Triton 3.6.0、pytest 9.0.2。Torch 源码身份为 `70d99e998b4955e0049d13a98d77ae1b14db1f45`。环境继承 system site-packages；NumPy/pytest 来自基础环境，Torch/Triton 来自现有 venv。真实导入路径和继承配置已留存，没有假装环境已隔离。Triton 未执行，原有 pynvml 弃用 warning 保留。

| 检查 | 实际证据与结果 |
|---|---|
| 迁移后原 FP64 smoke | 3/3 通过 |
| 原生 INT8 后端 | 五组 `(M,N,K)`：`(1,1,128)`、`(2,3,256)`、`(3,5,512)`、`(16,8,512)`、`(32,16,256)`；contiguous / transposed-view B 共 10 个探针通过 |
| 原始整数 D | 保存实际 A、B、CUDA INT32 D、shape/stride/dtype；含 padding 的 3072 个 D 元素与独立 INT64 点积精确一致；覆盖 signed weight 边界与 tails |
| `int8_online` | 原 37 fixtures + 临时较大 M paired C1/C2，39/39；另 3 个生命周期记录，共 46 次正向调用通过 |
| `int8_expanded` | 同样 39/39 + 3 个生命周期记录，共 46 次正向调用通过 |
| 数值误差 | 每种策略 1944 个输出元素全部 **0 ULP**、最大绝对误差 0；合计 3888 个元素；未修改 2-ULP gate |
| 生命周期 | 同 context、同 activation buffer 更新；C1 输出 3→6，C2 输出 1→2→1；W 改变后新 prepare，输出 6→12，weight key/context identity 改变 |
| 异常 release | 每种策略在真实 INT8 run 后故意抛错一次，均分类 `run_error`、release 完成、correctness=`not_measured`；不计入数值通过 |

最终第二阶段共 **86 条记录：84 条正向、2 条预期 run_error**。每种策略实际执行 47 次 `_int_mm`（含故意抛错前的一次）；online 重建 47 次，expanded 在 43 个 prepare 中各重建一次。运行记录保存最后一次 GEMM 的 operator、真实 device、尺寸、strides、输入/输出 dtype 和调用计数；直接 D 检查来自上表 10 个后端探针，不声称所有 candidate 中间 D 都是外部输出。

这是实际 INT8×INT8→INT32 路径的直接证据，不是根据 FP32 Y 接近或运行速度推断。固定版本 [ATen `_int_mm` 源码](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Blas.cpp#L805-L842) 的 shape 检查和 `int8_gemm` 调用也与观测相符。两种 B 布局均通过所测探针；候选统一采用 contiguous B。没有执行 Triton fallback，也没有以 profiler/反汇编证明某个具体 MMA 指令或最优性能。

## 数值发现与一次 harness 修复

在历史 row-2 fixture 上，本轮实际观察到 scalar division scale bits=`0x3d50e1c3`，tensor division 与 oracle 均为 `0x3d50e1c4`；codes 相同。独立诊断的 scalar 路径 Y 最大 2 ULP，tensor 路径为 0 ULP。nearest-even ties、全零行、一个 FP16 subnormal case 的 tensor scale/codes 均与 oracle 精确一致，诊断 Y 也为 0 ULP。这些诊断的 Y 使用 FP64 GEMM，明确区别于上面的 INT8 后端探针和两个新 candidate。

此观测与固定版本 [CUDA scalar division 的 reciprocal 优化](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/BinaryDivTrueKernel.cu#L32-L60) 一致；本轮直接保存了 GPU scale/codes，不再仅依赖先前离线复现。未证明所有合法 X/scale 极值均已覆盖。两个新策略采用 tensor division 后，所测完整 C2 fixtures 没有残留未解释差异；原 FP64 candidate 保持原样。

第二阶段第一次尝试在首个 INT8 case 后停止：该 case 数值 0 ULP、release 完成，但新脚本将带 `GPU-` 前缀的 NVML UUID 与 PyTorch 返回的 bare UUID 直接比较，误报设备不同。核对原始设备字段后，仅修复 UUID 格式归一化，并添加异卡/非法值必须拒绝的回归。没有修改 candidate 数学、contract 或 gate；同卡复查仍空闲后才重新执行。首次失败源码、日志、单条通过记录及其 4.407 秒预算均保留，不算作最终 86 条的一部分。

## CPU 回归、资源口径与证据

- 本地完整 pytest：**205 passed**，PyTorch 2.13 / NumPy 2.3；现有 diagnostic：122 条，116 pass、6 个预期 numerical/mutation 拒绝，全部 controls 符合预期。
- 远端现有 PyTorch 2.11 / NumPy 1.26 环境，显式隐藏 CUDA 后运行 CPU pytest：**205 passed**；不把它当成 GPU 证据。
- 新增 [CPU 回归](../../tests/test_int8.py) 覆盖 widened reconstruction、精确 D、padding、两策略阶段差异、同 buffer 更新、release、unsupported 分类、无浮点 fallback、UUID 格式及 canonical alias 排除。
- CPU-only 离线复核最终 86 条 retained fixtures：重新核对 reference/oracle、输出及 514 个 worker artifact 引用 hashes；回传 780 个证据文件全部匹配 manifest。8 个受保护文件和既有 4475 个历史 evidence 文件 hashes 未变。

prepared storage 按根 storage 去重，**canonical aliases 不计入私有新增 bytes**，但仍单独报告 canonical bytes。所测 online owned prepared storage 为 `8N` bytes；expanded 为 `K·Npad + 8N` bytes，包含 FP64 outer-scale copy。online 借用的 qW/b/z 字节数另列 `canonical_alias_bytes_excluded`。这只是可见 context tensors 的派生统计，不是完整 device footprint 或内存合规证明；canonical buffers 仍由 harness 保持存活，不能因排除重复计数就视作没有成本。

没有启用 `--measure`。自动记录的 load/prepare/first-call wall 仅作诊断，不作两策略性能比较；GPU events、重复 run latency、allocator phase peaks、临时 workspace 峰值、库内存与 energy 均保持 `not_measured/null`。fixed-W 重建转移到 prepare 后，其 setup 和 persistent storage 仍须在后续 R-lifecycle 中核算。

脱敏 [证据索引](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/provenance/milestone3.json) 记录起点、各阶段 source manifest/bundle hashes、测试环境、摘要和原始归档 hash。实际原始证据位于 ignored `artifacts/milestone3/20261015T031624Z/`：`remote_evidence/validation/phase1`、首次失败的 `phase2`、最终 `phase2_fixed`，以及预算、preflight、CPU logs 和离线 audit。历史 artifacts 未覆盖。GPU 所测 package SHA256 为 `5db1fca41574dec029677a05b4a46f27330eab9df4b6c4709723993e239c28eb`。

本地可复跑：

```bash
python -m pytest -q
python -m c1c2_prototype --device cpu --suite diagnostic
python -m c1c2_prototype --device cpu --suite smoke --candidate int8_online --candidate int8_expanded
python tools/check_repository.py
```

H100 实际执行入口为 [预算 supervisor](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/tools/milestone3_validate.py) 的 `--phase probe` 和 `--phase candidates`，后者调用 [受控 suite](https://github.com/yilin-610-c/quant-bench/blob/archive/pre-cleanup/tools/milestone3_candidate_suite.py)。均默认不执行 GPU；执行必须显式提供 execution flag、已分配 UUID、allocation note、独立 output 和同一 budget ledger。ledger 不是调度器，不会代替合法分配或空闲复查。实际 argv/cwd/环境保存在原始证据，未将私有主机参数做成代码默认值。

## 下一轮是否可以比较 latency/memory

**已具备开始小规模计量接口 smoke 的正确性前提；可信 latency/memory 比较仍未就绪。** 所测后端稳定、没有未解释数值失败，但事件/同步边界、allocator peaks 与临时资源观测尚未实测，完整资源口径仍有缺口。先在另行授权的单卡有限 scope 验证计量入口和 setup/persistent/runtime 分账，再形成明确的实验比较条件；不能直接把本轮诊断 wall 值当 latency，或把局部 storage 数字当完整内存比较。

本轮已停止 GPU 执行，无后台守候；未进行 energy、agent orchestration、leaderboard、autotuning 或性能优化。未冻结正式 workload、R、memory cap、统一 score 或 tolerance。
