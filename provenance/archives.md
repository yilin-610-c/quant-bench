# 来源、证据存档与 authority

唯一维护的 [contract](../contracts/c1_c2_semantic_contract_v0.1.md) 仍为 draft。原工作区文件和实验内的 source snapshots 是历史证据，不是并行维护的正确性规范。

[migration.json](migration.json) 记录每份迁入文档的原始/派生 hash。contract 仅修改一个相对链接；检查器通过逆向替换该链接后核对原 SHA256，防止公式、S1–S5、OPEN 项或状态被改写。其他旧文档添加历史标记、重定位链接并脱敏；不修改外部原件。

[archive_files.json](archive_files.json) 保存原有全部 C1/C2 artifacts、prototype/documents 和选定历史审计锚点的相对路径、大小与 SHA256。约 2.9 GB 的既有 benchmark 审计、依赖包、上游副本未纳入本仓库，也不将该清单描述成这些外部项目每个文件的全量 hash。原 artifacts、CPU/H100 原始日志与敏感 metadata 保留在团队控制的外部目录，不随 clone 发布。

外部根目录通过调用方显式提供：

```bash
python tools/check_repository.py --legacy-root /path/to/original-workspace
```

不提供该参数时，只检查当前仓库内容、链接和 contract 迁移；外部证据状态明确为 not_checked。它不从私有默认路径查找或下载资料。

以下证据组可按 inventory 的 path 查找：

| 组 | 原工作区相对入口 | 内容 |
|---|---|---|
| CPU | `artifacts/c1c2_prototype/` | 原 pytest、122-record diagnostic、measure smoke、fixtures 和源码 |
| H100 | `artifacts/c1c2_h100_validation/` | 原始占用/环境、部署源码、GPU outputs、错误后处理日志与 CPU-only 汇总 |
| QServe | 根目录 archaeology 报告与 early brief | 论文/代码 pins 和候选来源 |
| 早期 benchmark 审计 | `audit/`、`benchmark_audit/` 的已列出文档/manifest | 相关证据背景；未导入其执行授权或 benchmark policy |

`tests/fixtures/h100_c2_row2.json` 是由已保存的合成 diagnostic 输入与输出提取的单行文本 fixture，包含其原始 NPZ hash，可在无外部 artifacts、无 GPU 时运行回归。它不包含模型权重、真实用户数据或私有运行配置。

新仓库的 raw run evidence 仍默认写入 ignored `artifacts/`。提交的 reports 为派生结果；保留 source/config/contract 身份及统计边界，不以编辑旧日志纠正历史错误。
