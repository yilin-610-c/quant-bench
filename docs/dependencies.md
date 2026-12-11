# 依赖与运行环境

从仓库根目录使用已安装项目的解释器，或在依赖齐备时设置 `PYTHONPATH=src`。当前 Benchmark 的依赖以 [pyproject.toml](../pyproject.toml) 的 bench extra 为准，包括 PyTorch、Pydantic 和 safetensors；原生扩展另需 Ninja 与编译器。CPU 快速复现见[运行说明](../benchmark/README.md)。

| 用途 | 已记录的环境 |
|---|---|
| 当前原型 CPU 验收 | Python 3.11、PyTorch 2.11 CPU；CI 固定的小版本与安装步骤见 [cpu.yml](../.github/workflows/cpu.yml)。 |
| R4 H100 实测 | Python 3.10.16、PyTorch 2.8.0+cu128、Triton 3.4.0、CUDA 12.8、驱动 595.58.03。设备与测量口径见[实验报告](../reports/quantbench/r4/results.md)。 |
| 早期原型本地环境 | quantdec-vllm-sm89 曾记录 Python 3.11.15、NumPy 2.3.5、pytest 9.1.1、Torch 2.13.0+cu130、Triton 3.7.1，用于追溯当时验收。 |

共享环境遵循[H100 使用规则](hpc.md)。任务目录、合同和配置随 checkout 读取；当前 Evaluator 将 JSONL 写入命令指定的输出文件。
