# 工作记录

## 2026-10-22  已审核 H100 Kernel 执行前兼容性修复
- 做了什么：设备映射改用 NVML 工具的 XML；为旧 bubblewrap 增加显式兼容参数与干净环境，修正 Python 基础环境挂载。
- 结果/数字：101 项选定 CPU 测试通过；专项39项通过，其中3项为无 CUDA 的本地 namespace；原122条 CPU diagnostic 全部符合预期。
- 结果文件：`artifacts/h100_smoke_preflight_fixes/20261022T054558Z/`；简报见 `reports/h100_smoke_preflight_fixes.md`。
- 问题与决定：旧工具不能禁止嵌套 user namespace，兼容模式只用于已审核源码；不把本地测试当远端 GPU 验收。首次假 runtime 路径失败原样保留。
- 下一步：review Draft PR，单独确认 GPU7 上的执行范围后先验证远端导入/设备，再执行已审核 C1/C2；本轮未连接 HPC 或运行 GPU/Agent/API。
