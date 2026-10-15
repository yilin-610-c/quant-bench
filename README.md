# Paper-informed kernel-agent benchmark：C1/C2 pilot

本研究从 low-bit quantization 论文中抽取 GPU runtime features，将其写成可审查的任务语义，再评价 kernel agent 的正确性和效率。QServe/QoQ 是 feature 来源；正确性由人工审查后的 contract 决定，不要求复制论文 kernel。

当前仅有 **exploratory C1/C2 原型**，尚无正式 score、正式 workload 集合或性能 baseline。C2 是 primary task；C1 是 control/decomposition task。

| Task | 每次调用的输入与计算 |
|---|---|
| C1 | A8 codes / row scales + fixed packed W4 → group-dependent integer reconstruction → linear |
| C2 | FP16 X → runtime per-row symmetric A8 quantization → 与 C1 相同的 W4 consumption |

两者 stateless，允许 prepare、私有布局、workspace 和多个 GPU kernels。固定权重准备成本必须可见。现有 FP64 Torch candidate 是集成正确性对照，不是优化性能 baseline。

## 当前维护入口

- [Semantic Contract v0.1](contracts/c1_c2_semantic_contract_v0.1.md)：**唯一维护版本，仍是 DRAFT / NOT FROZEN**。本轮实验使用已授权的 S1–S5 推荐值，不意味着正式冻结。
- [实验 policy](configs/exploratory_policy.json)：固定最多 2 FP32 ULP；未放宽。
- [依赖与复现](docs/dependencies.md)、[本轮 CPU 验证](reports/repository_validation.md)。
- [六个 GPU 数值差异](reports/numerical_differences.md)、[环境来源](reports/environment_reproducibility.md)、[下一步 baseline](reports/baseline_readiness.md)。
- [Milestone 3：H100 INT8 验证](reports/milestone3_int8_validation.md)：online-staged / prepare-expanded 已通过所列 GPU correctness；尚未计量。
- [原始证据与 SHA256 索引](provenance/archives.md)：旧工作区是外部历史快照，不是另一个当前 contract。

## 从 fresh clone 运行 CPU 验证

推荐 Linux、Python 3.10–3.12。完整 suite 需要 NumPy、pytest 和 PyTorch；不要求 CUDA、Triton 或 GPU。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.26,<3' 'pytest>=9,<10'
# CPU-only wheels，版本与已研究的 ATen 路径一致：
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python -m pytest -q
python -m c1c2_prototype --device cpu --suite diagnostic
python -m c1c2_prototype.numerics
python tools/check_repository.py
```

已有兼容依赖时，无需重新下载 Torch；可用 `python -m pip install --no-deps --no-build-isolation -e .`。也可不安装项目，在仓库根使用 `PYTHONPATH=src python -m c1c2_prototype ...`；pytest 已配置 src 路径。当前支持 research checkout / editable installation，不将缺少 repository contracts/configs 的独立 wheel 声称为支持的部署包。

默认 diagnostic 应有 **122 条受控记录：116 pass、6 个预期拒绝**。CLI exit 0 表示所有正/负对照符合预期，不表示错误候选也通过。原始日志、fixtures、outputs 和 manifests 写入被 Git 忽略的 `artifacts/`。

## GPU 边界与协作

历史 H100 验证通过 43 条正向记录、47 次调用，最大 2 ULP；原始汇总脚本的额外 bitwise 断言失败与离线修正均有记录。Milestone 3 另行授权后完成迁移 smoke、实际 INT8 后端探针及两种策略验证：每种策略 46 次正向调用、1944 个输出元素均为 0 ULP，两个受控异常 release 也符合预期。原始记录和一次 UUID 格式 harness 失败均保留，见上方报告。

新增 `int8_online` / `int8_expanded` 共用 INT8×INT8→INT32 `_int_mm`，分别在 run / prepare 重建 W8，随后采用 FP64 epilogue；不含 compressed-W4 fused kernel。CUDA 路径针对现有 PyTorch 2.11 验证，保守 INT32 支持界限超出时报告 `unsupported_backend`。默认 diagnostic 的既有 122 条组织不变；可单独选择新 candidate：

```bash
python -m c1c2_prototype --device cpu --suite smoke --candidate int8_online --candidate int8_expanded
```

本地与远端 CPU suite 均为 205 passed。本轮没有 `--measure`，不将正确性通过表述为已有可信性能或完整内存比较。

GPU 实验需要单独批准的 scope 和合法分配资源；本仓库没有默认空闲 GPU 轮询器或私有 HPC 配置。`tools/h100_readiness_probe.py` 默认仅说明就绪状态，不执行 GPU。energy 与 agent orchestration 均未实现。

仓库默认建议私有。合并、发布和推送步骤见 [CONTRIBUTING](CONTRIBUTING.md)；未选择开源许可证，未配置未知 GitHub remote。
