# 依赖与运行

- Python 3.10–3.12；NumPy `>=1.26,<3`；pytest `>=9,<10`；PyTorch `>=2.11,<2.14`。
- CPU 测试和 diagnostic 使用已有环境，无需 CUDA 或 Triton。
- Triton W4 GPU 候选当前要求 CUDA 和 Triton 3.6.x；其他版本会被拒绝。
- 本地已有 `quantdec-vllm-sm89` 环境：Python 3.11.15、NumPy 2.3.5、pytest 9.1.1、Torch 2.13.0、Triton 3.7.1；用于本次 CPU 验收。
- 在仓库根目录设置 `PYTHONPATH=src`，然后运行 README 中的测试命令，无需重新安装包。
- CI 使用 Python 3.11、NumPy 1.26.4、pytest 9.0.2、Torch 2.11.0 CPU。
- 合同和配置随仓库读取；不支持脱离这些文件单独部署 wheel。
- 原始结果放在被 Git 忽略的 `artifacts/`；环境信息可通过 `python -m c1c2_prototype.environment` 查看。
