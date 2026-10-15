# Agent-facing task package

本目录只包含公开任务、ABI、stub 和可见测试。维护者通过 exporter 生成独立目录，附带 exact contract / policy 副本与文件 hashes。导出后无需完整研究 package。

建议先阅读 task.md、附带 contract、api.py 和 protocol.json，再实现 submission.py。visible_tests.py 只有硬编码公开手算值，没有 hidden oracle。

本轮不运行 agent。导出包/协议已准备不等于执行环境已隔离；启动前必须完成 isolation.md 的验收。subprocess、不同目录或删除 prompt 中的路径都不是安全隔离。
