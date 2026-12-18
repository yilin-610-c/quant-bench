# KV4 恢复值检查的复现方法

> 复算前设置环境变量 `QBENCH_ROOT` 指向仓库根目录，`QBENCH_ASSETS` 指向本地研究归档。原始记录单独保存。

2026 年 12 月 14 日 · 原有研究分支内的独立验证脚本 · 只读重放，不影响正式判分

## 输入与独立依据

- 在原归档中按程序、实际输入及评测端读回数据去重，684 条保留 681 条。调用数、独立程序数和错误种类分别计。旧输入全部视为回顾数据。检查原输入身份、冻结协议、候选当前输出与状态报告。独立 NumPy Oracle 与题包公开 PyTorch Reference 对所有输入交叉核对缓存和 FP16 输出。两者不一致时中止归因。
- 每个请求有 8 个 K 头和 8 个 V 头，每头存 128 个 4 位码和两个 FP16 参数，共 68 字节。独立提取 16 个逻辑头。每个请求可写 1,088 字节，其他位置保持原样。K 以旋转后转为 FP16 的结果为基准，V 不旋转。评测端独立解码一次，不让提交连续执行多个 token。
- 比较前各自解码 `D = FP16(s*q + FP16(-s*z))`，保留题面规定的偏置舍入和外层乘加舍入。O 表示 Oracle 的恢复值，D 表示候选的恢复值，x 为基准输入，s0、s 为两套尺度。计算误差时使用双精度。每个通道分别计算 A = |D−O|/s0，B = max(0, |D−x|−|O−x|)/s0，C = max(0, |D−x|−s/2)/s0。整头取每项各自的最大值，可能落在不同通道。整批要求所有头都符合。
- 三种方法共用参数和读回筛查。尺度须为正且数据有限。尺度、零点和读回均按绝对容差 0.002、相对容差 0.001 逐项对照。增加一项实验性范围检查，用两套元数据分别估计端点 −s·z、s·(15−z)，与基准头最小和最大值比较。每端比 Oracle 多出的距离须不大于 0.002 + 0.001 × 端点目标绝对值。它是额外筛查，无法证明严格的舍入合法性。两批记录中该项均未触发复核。
- 优先匹配每个头的完整字节。整组匹配才可通过已知路径，禁止在同一头里拼接不同路径的码、尺度和零点。路径位 1 为直接舍入，2 为 FP32 中转，4 为快速旋转，6 表示同时匹配 2 和 4。已知路径沿用已有结果，这里对整批额外记录读回偏差。只有未覆盖的头进入补充判定。结构异常中止该次研究复算。若候选没有可解释的已知结果且参数或读回未通过，留待复核。
- 校准仅用原归档 calibration 分组。保留已通过独立核对、满足共同筛查与输出要求且所有头均能由当轮可见路径解释的调用。各项门槛为校准头的逐项最大值，应用时用全精度及小于等于判断。若没有任何差异头，仅报告观测最大值，门槛为 null。隐藏快速路径时，77 次调用均与标准写回相同。没有根据另两组的门槛补填。当前输出单列，未用其异常标注缓存负例。

## H100 独立写回

先在本地冻结输入清单、三套校准结果和种子，再向个人计算目录同步输入。新实现只接收当前 QKV、页号、历史长度和初始缓存。评测程序不发送参考输出、后续读回投影或阈值。此验证无付费 Agent 调用。

| 来源 | 批次 | 选取方式 |
|---|---:|---|
| 随机 | 12 | 现有四种模板各三个新种子，从 4591121400 开始 |
| 模型投影 | 12 | 既有验证集原生 QServe 和 Llama 浮点投影各六组，不计为新模型样本 |
| 极值 | 8 | 长度 63、128 各筛 4 组，对旋转结果中决定量化范围的通道，优先选择接近 FP16 舍入中点的输入 |
| 码边界 | 8 | 相同长度各筛 4 组，排除已选行。非极值通道的量化坐标距半整数不超过该通道一个相邻 FP16 间距对应的码距，再按旋转值距 FP16 中点排序 |

每个长度使用固定种子生成 8,192 行原始 K，每行保留全部 8 个头。选取先于新实现运行，不修改任何程序输出。边界输入用于覆盖数值敏感情况，不能与随机样本合并估计自然发生频率。

新 CUDA 程序以 FP64 计算角度和三角函数，将系数转为 FP32，显式分开乘法和加减，旋转后转为 FP16。将 K 和未旋转的 V 编码到物理页。每批独立恢复初态两次，核对只读输入、两次完整缓存和中间数据。原快速旋转程序独立运行，用于识别已有路径。CPU 用单独的旋转、标量舍入、字节打包和地址计算复算，再核对中间值及全部页。仅说明该实现遵循预定的计算过程。未验证注意力计算、性能或所有可能实现。

硬件为 NVIDIA H100 80GB HBM3，PyTorch 2.8.0+cu128、CUDA 12.8、NVCC 12.8.93、驱动 595.58.03。CPU 复算为 PyTorch 2.11.0+cpu 和 NumPy 1.26.4。

## 复现步骤

从 WSL 的 qserve-r4 项目目录运行。依赖上一轮本地归档和原项目环境，以下命令不申请 GPU。研究脚本写入新目录，既有归档不覆盖。重放保存的设备结果时须使用同一次冻结的输入及源码。

```bash
cd "$QBENCH_ROOT"
F=$QBENCH_ASSETS
W="$F/workload-lab/corpus-2"
A="$F/workload-lab/kv4-acceptance"
R="$F/workload-lab/kv4-reconstruction"
PY="$F/qserve-closeout/cpu-env/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=''
APP=validation.qserve.kv4_reconstruction_study
D=$(mktemp -d)
"$PY" -m "$APP" freeze "$W" "$A" "$D"
cmp "$R/run/freeze.json" "$D/freeze.json"
ln -s "$R/run/device" "$D/device"
"$PY" -m "$APP" analyze "$W" "$A" "$D"
diff -qr "$D/archive" "$R/recheck/archive"
diff -qr "$D/verified" "$R/recheck/verified"
"$PY" -m pytest -q tests/test_kv4_reconstruction.py tests/test_kv4_acceptance.py
```

如需在 H100 重新执行，完成 freeze 后跳过上述设备结果链接步骤。在与已有 corpus-2 同级的个人新目录中放入 cases 和 scripts 两个目录。cases 只复制本轮冻结输入。scripts 复制 validation/qserve 下的 kv4_append.cu、kv4_append_probe.py、kv4_append.sh、kv4_replay.sh、kv4_replay.py 和 kv4_rope_probe.py。在该新目录执行 `bash scripts/kv4_append.sh`，等待空闲卡检查和隔离进程完成。复制 device 整个目录到本地新 D，运行 analyze。计算节点沿用已有只读实验快照和软件环境。

## 读表

- archive 是旧记录，verified 是本次设备写回。calls.csv 一行是一批输入的一次程序调用。differences.csv 只列与标准结果有差异的头。索引从零开始。y_pass 留空表示未执行 Attention。A、B、C 为本行范围的最大值，C_exact 表示 C 最大处的整头与 Oracle 完全相同。channel 为该差异头中 A 最大的通道。
- single 为独立使用一种方法，all 为先匹配全部已知路径，hide_mid 和 hide_fast 分别隐藏中转和快速旋转。后两列只用于旧归档的模拟。known 表示已匹配，candidate 表示在实验性上限内，review 表示待查，uncalibrated 表示没有差异样本可用来校准。summary.json 的 false_acceptance 为 null，表示没有可供估计的真实缓存负例。
- 正式判据和参考实现没有改动。公开的结果目录只保留统计、输入标识和少量诊断数字，完整输入及设备缓存留在工作区私有归档。


[结果](../reports/kv4-reconstruction.md) · [上轮归档](kv4-acceptance.md)
