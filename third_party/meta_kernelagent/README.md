# 固定 Meta KernelAgent 运行切片

来源为 [Meta/PyTorch KernelAgent](https://github.com/meta-pytorch/KernelAgent/tree/e0647170da36ef9b059ac0bd3d60103aa4ed378b)，commit `e0647170da36ef9b059ac0bd3d60103aa4ed378b`。仅纳入 generation/manager/verification、prompt templates 和 provider 的导入闭包，不纳入 UI、独立 optimization agent 或 KernelBench。

上游文件遵循所附 [Apache-2.0 LICENSE](LICENSE)。这不替本研究仓库选择许可证。`pyproject.toml` 是上游原始依赖说明，不应用它安装完整 UI；本轮只安装 [Mock 运行依赖锁](../../configs/meta_mock_requirements.lock)。没有安装 OpenAI/Anthropic SDK 或运行真实 provider。

`upstream_manifest.json` 固定原始 bytes；两个修改文件的原始版本另保存在 `original_blobs/`。`integration.patch` 仅禁用 Agent 自动 dotenv/key 读取，并在注入 fail-closed provider 时禁止原 mock fallback。`adapted_manifest.json` 固定适配 bytes。维护代码会核对所有 hashes 和 patch 重建结果。

其余注入位于独立 coordinator bootstrap：严格 Mock factory、Candidate 格式、可信验证 RPC、两个公开任务模板和调用 instrumentation。原两个模板忽略 problem_description，故以 overlay 纳入完整公开规范并移除本任务不适用的 wrapper/融合/Torch 禁令。原 `generate_kernel`、seed generation、manager、多进程 worker、history 和 refinement 循环实际执行；不是未修改的上游 Agent，也没有启用其性能优化搜索模块。
