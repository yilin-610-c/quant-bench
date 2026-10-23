# 依赖与运行

- Python 3.10–3.12；NumPy `>=1.26,<3`；pytest `>=9,<10`；PyTorch `>=2.11,<2.14`。
- 使用已有 `quantdec-vllm-sm89` 环境，不需要重建环境或安装 Torch。
- 本地验收版本：Python 3.11.15、NumPy 2.3.5、pytest 9.1.1、Torch 2.13.0+cu130、Triton 3.7.1。
- CPU 测试不需要 CUDA；Triton W4 的实际执行需要 CUDA 与 Triton。
- 在仓库根目录设置 `PYTHONPATH=src`；子进程自动使用相同解释器及受控包路径。
- CI 使用 Python 3.11、NumPy 1.26.4、pytest 9.0.2、Torch 2.11.0 CPU。
- 合同和配置随仓库读取；不支持脱离仓库资源单独部署 wheel。
- 结果写入被 Git 忽略的 `results/`。
