# C1/C2 仓库整理：实际验证与交付

日期：2026-10-14。模式：exploratory。结构化结果见 [validation_results.json](validation_results.json)。

## 修改与维护边界

已在独立目录建立本地 Git 仓库，保留 package 名与 CLI，采用 src/tests/contracts/configs/docs/reports/provenance。原工作区和原实验 artifacts 未移动或改写；新仓库 contract 是唯一维护源，旧文件是按 hash 标记的历史快照。

contract 仅改一处相对链接：原 SHA256 `aa47cc6c068a4390335edd27f4addaa221de115373cf4f981c321fd3572125a3`，迁入后 `8724ff59539bf416dd0e5c870eee931d94cbd07100a76356c5eeb8f71c9c5189`。逆向替换链接后的 hash 与原件一致，公式、S1–S5、状态、合法域与 OPEN 项完全不变。policy/profile 的 canonical JSON hashes 也保持一致，见 [migration](../provenance/migration.json)。

[Source migration](../provenance/source_migration.json) 记录每个 Python 文件的来源与当前 hash。reference、oracle、fixtures、数学 candidates、Torch candidate 和 measurement 均 byte-identical；改动集中于路径、配置加载、导入来源、缺失 metric 文案与汇总，新增离线分析和回归。prepared/run/release、canonical ABI、2-ULP gate 保持不变。

README、依赖文档、PR 模板、Git ignore 与 CPU-only CI 已添加。没有配置 GitHub remote、推送或选择开源许可证。提交采用本机已有 Git 身份；团队建立私有远端后按 [贡献说明](../CONTRIBUTING.md) 填入实际 URL 推送。

## 实际测试

| 检查 | 实际结果 |
|---|---|
| 迁移后完整 CPU pytest | **111 passed**，包括原 100 个测试与 11 个新回归 |
| 122-record CPU diagnostic | **116 pass / 6 预期拒绝**；全部 outcome 符合预期，无 oracle disagreement；正向最大误差 0 ULP |
| 临时 editable install | 无网络、无新依赖安装成功；unset PYTHONPATH 后仍导入新 src，Torch CPU smoke 3/3 |
| 新 clone，旧工作区之外 | `/tmp` 新源码中 111 tests、三个 Torch CPU smoke、numerical analysis、repository checks 全通过 |
| 保存 GPU 输出的离线分析 | 独立 oracle 与 reference 相同；倒数乘法预测重现所提取行的全部 8 个历史输出，codes 不变 |
| 来源与 Git 内容检查 | 4,475 个外部文件 hash 核对；732 个新 worker artifact 引用 hash 核对；本地链接、私有内容与 contract 逆向 hash 检查通过 |
| GPU probe 默认行为 | 仅输出 prepared 状态，未执行 GPU |

fresh-clone 测试使用初始提交 `9b87116579b4041fa2773eb7225daf8836dada86`，后续只有文档、结果摘要和 Markdown whitespace 属性更新；受测代码、tests、configs、contract 未变。新 clone 显式使用其自身 src，未通过旧目录补齐 contract/configs/fixtures。已有 CPU 依赖仍被复用；这不是独立依赖安装验证。

## 实际命令与证据

在新仓库根目录，使用已存在的兼容 Python 解释器（版本见 [依赖文档](../docs/dependencies.md)）：

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q --junitxml=artifacts/migration/pytest.xml
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m c1c2_prototype --device cpu --suite diagnostic
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m c1c2_prototype.numerics --output reports/numerical_details.json
python tools/check_repository.py --legacy-root /path/to/original-workspace
```

editable 验证另在 ignored artifacts 中创建继承现有依赖的临时 venv，以 `PIP_NO_INDEX=1 python -m pip install --no-deps --no-build-isolation -e .` 安装。fresh clone 通过 `git clone --no-hardlinks` 创建；测试使用其绝对 src 路径，实际 argv、cwd、退出状态与 stdout/stderr 在 ignored `artifacts/migration/` 留存。JUnit、diagnostic log、安装日志、fresh-clone logs 和 hash 索引未进入 Git。

external archives 不随 clone 发布，检查器默认明确报告 not_checked；指定 legacy root 后才核对原始文件。新 CPU evidence 的绝对路径和机器 metadata 也仅存 ignored artifacts；提交的报告与历史派生副本已脱敏。

## 未验证、review 与下一步

本轮**没有新增 GPU 执行、HPC 安装/修改、后台轮询、性能测量、energy 或 agent 实验**。迁移后 H100 行为、INT8 GEMM 能力、compressed-W4 consumer、GPU timing/memory 和新的独立依赖环境均未验证。GitHub CI 仅已配置，未运行，不能声称远端绿灯。

合并前应 review：contract 仍为 draft；汇总与数值回归没有增加额外 acceptance gate；原始证据与脱敏派生资料的分享权限；可选 Torch 与 CI 依赖策略；源码与环境来源记录。发布前另行决定许可证、仓库可见性与外部 artifact 访问方式，不能以私有仓库为由提交凭据或敏感日志。

建议的下一次 GPU 实验见 [baseline readiness](baseline_readiness.md)：单张合法分配 H100，最多 15 分钟，原三个 smoke、保存差异 case 的 quantizer 诊断、三个 INT8 GEMM 正确性探针，不测性能或调优。该 scope 仍需单独明确授权；本轮仅准备入口，不自动执行。其后才实现在线 staged INT8 baseline，再研究 compressed consumer。
