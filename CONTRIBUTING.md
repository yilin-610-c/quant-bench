# 研究协作

当前仓库建议保持私有，尚未选择开源许可证；发布前须由团队审查来源、引用与分享权限。

contract 的当前唯一维护版本位于 `contracts/`。它仍为 draft；代码采用已获实验授权的 S1–S5 与 configs 中的 2-ULP policy，不代表正式冻结。语义变更应独立 review，不能通过调整 oracle、容差或 fixtures 来掩盖失败。

提交前执行 README 中的 CPU checks。GPU 执行必须另有明确 scope 和合法 allocation；不得默认轮询共享 GPU、安装系统软件或更改驱动。原始 evidence 不重写；派生报告记录 source/hash 与未验证事项。

raw artifacts、机器路径、主机地址、GPU UUID、密码和私钥不提交。新模块不应带私有 HPC 默认配置。先显式暂存允许的目录，再检查 `git diff --cached` 与 `python tools/check_repository.py`。

若有已配置 Git 身份，可创建本地初始提交；不设置未知 remote。不编造身份。团队建立私有远端后，由维护者将实际 URL 填入：

```bash
git remote add origin 'REPLACE_WITH_TEAM_PRIVATE_REPOSITORY_URL'
git push -u origin main
```

不能将未执行的 GitHub Actions、GPU probe 或性能路径描述为已通过。
