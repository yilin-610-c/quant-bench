# 环境来源与复现边界

历史报告中的跨环境 NumPy 导入并非只能归因于 `PYTHONPATH`。已读取现有 HPC venv 配置：`include-system-site-packages=true`，base Python 来自另一个 Conda 环境。历史建环境记录也明确说明其目的为复用依赖。目标 venv 中的 Torch 与 base 环境中的 NumPy 混合导入，与该配置一致；`PYTHONPATH/PYTHONHOME` 未设置，不能证明依赖隔离。

已检查的目标 venv `.pth` 为 CUDA bindings redirector 和 setuptools 的 distutils hook；没有据此认定所有 base 环境 `.pth`、sitecustomize 或第三方脚本均已审计。完整路径属于外部私有 metadata，提交内容仅保留脱敏事实与 [来源索引](../provenance/archives.md)。本轮实施未修改 HPC 环境，也没有新建或启动 GPU 作业。

维护代码现在记录解释器、base prefix、sys.path、venv 配置、包版本和导入来源。加载 candidate 后重新采集 provenance，避免只保存导入 Torch 之前的 metadata。读取这些信息不需要 CUDA 初始化。

为可重复性能研究，建议后续在用户目录建立不继承 system-site-packages 的环境、固定直接和传递依赖，明确 wheel 来源，并检查实际导入位置；这是待批准的环境准备，不是本轮已完成的修复。不能只用 `python -I` 或清空 `PYTHONPATH` 就宣称消除了 venv 的 system-site-packages 继承。

本轮测试使用既有本地依赖。临时 editable-install venv 也显式继承这些依赖；它只验证安装与路径入口。独立依赖环境、CPU CI 所选 wheels、整理后的新环境 H100 行为均仍待实际验证。历史 GPU 正确性证据依然有效于当时的记录环境，不能直接转移为新环境的性能就绪证明。
