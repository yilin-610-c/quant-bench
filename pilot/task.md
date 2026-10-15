# C1/C2 compressed execution pilot

这是 exploratory task，不是已经冻结的 benchmark。C2 为 primary，C1 为 control。随导出包提供的 `contracts/c1_c2_semantic_contract_v0.1.md` 是本次 S1–S5 实验规范的精确副本，身份见 `manifest.json`；本文不覆盖其数值定义。

C1 输入 A8 codes/scales 与固定 W4；C2 输入当前 FP16 X，运行时执行相同的 per-row symmetric A8 quantization，再消费 W4。

- G=128 沿 K；`r[n,k]=b[n,k//128]*(q[n,k]-z[n,k//128])`，实际 r 必须位于 signed INT8；`W_hat=sW*r`。
- C1 `Y*=RN32(sA*sW*sum(A*r))`。整数和数学上精确，scales 解释为其表示的精确实数。
- C2 非零行 `sA=RN32(amax/127)`；`A=clamp(RNE_integer(RN32(X/sA)),-127,127)`；零行 sA=FP32 1、A=0。不允许 bypass quantization。
- qW 是 UINT8 `[N,K/2]`，even K code 在 low nibble；b/z 为 UINT8 `[N,K/128]`，z 为未缩放 UINT4 zero；sW 为 FP32 `[N]`。
- C1 A 为 INT8 `[M,K]`、sA FP32 `[M]`；C2 X 为 FP16 `[M,K]`；Y 为 FP32 `[M,N]`。K 正且整除128；M/N 任意正整数。dense contiguous、自然 dtype alignment，不保证16-byte alignment，无越界 padding。
- 输入只读，输入/输出不重叠；本次 Y 不得依赖过去 activation。最终输出接受固定最多2个FP32 ULP，零符号不区分，NaN/Inf拒绝。完整合法域及舍入以附带 contract 为准。

## Submission

提交目录及 `module:Class`，class 提供 `prepare(weight,static_spec)`、`run(context,task,inputs,Y)`、`release(context)`；`weight` 按 api.py duck typing 提供字段和 arrays()。prepare 只收到固定 W 与静态 M/N/K/G，不收到未来 activation。允许多个 kernels、workspace、私有 packed layout、代数变换和不同合法算术。

## 本 pilot 的额外执行准入

这是独立 experimental compressed track，不修改数值 contract，也不冻结整个 benchmark 的 expansion policy。禁止在 prepare 或 global workspace 保存完整重建权重，包含换 dtype、分块命名或其他等价全量展开；允许 tile-local 表示、packed 私有重排和多 kernel flow。不得硬编码 hidden fixture/shape 的输出。数值通过不证明 compressed admission：必须另行审核 source 与 allocation/compiled evidence，缺证据记 unknown，不作为压缩执行通过。

首批工具为 Python、现有 PyTorch/Triton。GPU 操作通过受控 evaluation 入口计账；不联网、不安装依赖、不做隐藏 autotuning/旁路 GPU 实验。不要导入评测仓库或 oracle；可见例子不是全部 correctness cases。
