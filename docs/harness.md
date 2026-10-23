# Harness v1 使用说明

在仓库根目录设置 `PYTHONPATH=src`，使用已有 Python 环境：

```bash
python -m qkbench.harness.evaluate --task c2 --solution src/qkbench/baselines/c1c2/triton_w4.py --split dev
python -m qkbench.harness.evaluate --task c1 --solution src/qkbench/baselines/c1c2/torch_fp64.py --split hidden --device cpu --no-timing
```

Python 入口是 `evaluate(task, solution_path, split, device, *, seed=None, timeout=120, measure=True, output_dir="results")`；task 可为 c1/c2 或实现 Task 接口的对象。CPU 不跑 GPU workload。hidden 默认现场随机 seed；研究复现可显式传 seed，但不在 hidden 返回值中展示。
提交文件导出 `prepare(weights, static_spec)`、`run(ctx, inputs, out)`、`release(ctx)`；输入为已在目标设备上的 torch tensor 字典，run 写满 out。题面在 `src/qkbench/tasks/c1c2/`，模板在 `src/qkbench/tasks/solution_template.py`。

父进程保留答案并比较输出；子进程只有当前权重/输入文件，prepare 返回后才交付激活，环境变量使用白名单。执行目录在结束后清理，超时终止本次进程组；这用于防意外破坏和常见作弊，不提供对抗恶意代码的隔离。
错误分为 build_error、runtime_error、timeout、wrong_shape_dtype、nonfinite、numerical_mismatch、input_mutation、suspicious_timing。父进程用例/oracle 错误直接报错，不归咎于提交。

每次运行生成 `results/<时间>/result.json` 和 `feedback.txt`：

| 字段 | 含义 |
|---|---|
| task / split / solution / environment | 任务、分区、提交文件名、commit/dirty、GPU/驱动和软件版本 |
| summary | 是否全部通过、用例数及失败类别计数 |
| cases | dev 的逐用例名称、tags、shape、逐调用检查、prepare/first_run、释放结果 |
| workloads | dev 的完整输出检查、原始 timing samples、median/IQR、清缓存字节数、SOL、score_eligible |
| hidden_performance | hidden 的 workload 总数与匿名 SOL 比例；hidden 的 cases/workloads 为空 |

GPU 默认 M∈{1,64}、N=K=4096：first run 后 warmup 5 次，再测 60 次，每次用新的激活，计时前写入 2×L2 缓冲区。事件覆盖完整 run（含 C2 量化），停止事件前同步所有 stream；输入搬运、hash、输出检查和清缓存不计入时间。prepare 单独记录同步墙钟时间。IQR 是第 75 与第 25 百分位之差。
普通正确性用例全部由 reference 与独立 oracle 交叉验证；大型性能 workload 比较完整 reference 输出，且每次调用由父进程随机抽取至多 2 行×4 列用独立 oracle 核对，避免 Python 标量 oracle 成为主要运行成本。
SOL 是 max(外部字节数/理论带宽, 2MNK/稠密 INT8 峰值)，属于乐观下界；设备参数及来源见 `src/qkbench/harness/devices.json`。低于 0.8×下界的计时不可计分。未知设备/CPU 的 GPU 时间、下界或比例为 null；失败的 workload 不计分。

standard 反馈例：`c2: PASS`，随后逐项显示名称、shape 和 PASS/FAIL；失败时给最大 ULP、绝对误差与出错行列，报错限 2000 字符；workload 显示 median/IQR 与 SOL 比例。`--feedback minimal` 只给通过状态和类别。hidden 两档均不输出单例名称、shape、seed、报错或误差细节。
