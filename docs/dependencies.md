# 依赖、安装与复现范围

Python 支持范围为 3.10–3.12；NumPy `>=1.26,<3` 为数学 reference 所需。完整 CPU tests/diagnostic 还需要 pytest `>=9,<10`、PyTorch `>=2.11,<2.14`。Triton 不属于本 prototype 的执行依赖。仅安装 `.[test]` 不包含 Torch 正对照，完整 suite 使用已安装 Torch 或 `.[test,torch]`。

| 身份 | 已观察的依赖 | 状态 |
|---|---|---|
| 既有本地 CPU / 本轮迁移验证 | Python 3.11.15；NumPy 2.3.5；Torch 2.13.0（CUDA build 13.0）；pytest 9.1.1 | 实际使用；CPU 执行不需要 CUDA 可访问 |
| 历史 H100 | Python 3.10.16；NumPy 1.26.4；Torch 2.11.0+cu128；Triton 3.6.0；pytest 9.0.2 | 历史 GPU 证据，非本轮新执行 |
| GitHub CPU CI 配置 | Python 3.11；NumPy 1.26.4；Torch 2.11.0 CPU；pytest 9.0.2 | 已编写 workflow；未在 GitHub 执行 |

这张表记录两个已观察环境和一个待验证 CI 配置，不是跨平台 transitive lock。后续实测前应保存 `python -m pip freeze`、平台与 import provenance；不能凭版本相同宣称依赖隔离或 kernel 行为相同。

README 给出从新 venv 安装的命令。本轮不下载/安装新的依赖版本。editable 安装验证使用仓库内临时 venv、`--system-site-packages --without-pip` 和已有依赖；这是安装入口验证，不声称获得独立的依赖环境。临时环境和 pip 日志仅在 ignored artifacts 中。

本地环境只读检查：

```bash
python -m c1c2_prototype.environment
```

该命令记录包的实际/可解析导入位置、版本、解释器和 venv 配置，不调用 CUDA。输出可能包含私有绝对路径，应保存在 ignored artifacts，不能直接加入 Git。

代码与 contract/configs 作为 research checkout 一起使用，当前不支持把单独 wheel 搬到没有这些文件的位置。测试、source snapshot 和 worker 解析统一以该 checkout 为根；worker 显式使用本次 src 路径，避免从旧工作区回退导入。
