# M6 本地 CPU evaluator

本路径用于部署前验收。它不启动模型或 CUDA，不接管既有研究 CLI，也不自动获得 H100 执行授权。

```bash
PYTHONPATH=src python -m c1c2_prototype.agent_cli inspect-submission \
  --submission PROPOSAL_DIRECTORY --entrypoint entry:Candidate --output NEW_SNAPSHOT_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli isolation-check --output NEW_PROBE_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli evaluate-cpu \
  --submission PROPOSAL_DIRECTORY --entrypoint entry:Candidate \
  --trajectory CPU_TRAJECTORY --attempt ATTEMPT_ID --ledger TRUSTED_LEDGER_JSON \
  --output NEW_EVALUATION_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli dry-run --output NEW_FAKE_RUN_DIRECTORY
PYTHONPATH=src python -m c1c2_prototype.agent_cli test-ablation --output NEW_CPU_STUDY_DIRECTORY
```

evaluate-cpu 的 CLI 是小型受控见证入口；研究侧可用 agent_evaluator.evaluate 传入可信 C1/C2 Fixture。expected/oracle 只在 parent 中使用，不交给 worker。完整本地验收：

```bash
python tools/milestone6_validate.py --real-isolation --output NEW_VALIDATION_DIRECTORY
```

需已有 bubblewrap、prlimit、允许非特权 user namespaces，以及当前解释器对应的可只读挂载 runtime。没有能力时 probe 为 blocked、执行拒绝；不能跳过隔离后仍声称安全。普通 pytest 默认跳过真实 namespace 测试；设置 M6_REAL_ISOLATION=1 才运行，CI 的跳过不算真实隔离证据。

提交检查不导入代码。所有相对路径及文件 hashes、入口、声明依赖、编译配置共同生成 submission identity；目录只读复制后重新核对。外部入口、symlink、特殊文件和超限目录拒绝。该原型只接受已有 NumPy/Torch 的明确版本声明；不安装外部依赖。可信 runtime/边界工具、公开接口和 evaluator 身份共同绑定请求。源码导入只发生在 namespace worker 中。

agent-evaluation-v2 绑定 trajectory、attempt、task、submission、contract、policy 和 evaluation。公开类型见 [evaluation_api.py](../pilot/evaluation_api.py)。只允许 sanitized parent 反馈；压缩审核 receipt 必须有同一次绑定及 evidence hash。receipt 是可信 operator 的审核记录，不是候选自行签发的准入凭证。

预算为 parent-owned ledger，接受请求后先加锁持久化预约，才启动导入/build。失败占次数，重复 attempt 拒绝，未结算用量跨进程恢复后仍阻塞。最终验证不能改变已选 source。ledger 使用同一 boot 的 monotonic 时钟；无法确认时拒绝重置。CPU worker 实际 wall 与模拟 GPU allowance 分开保存；M6 GPU/费用/tokens 未测，不输出伪造计量。

worker 只回固定状态；数值通过由 parent 读取 DPS 输出后计算。结果同时记录 numerical、immutability 和 execution validity。字节检查只证明观察边界，不保证调用期间未暂时改写再恢复；正常退出不能证明任意 native candidate 真正执行了其 release。未知 candidate 的 Event 指标、压缩准入及完整 memory compliance 默认均不具备有效证据。

未来 GPU stream/profile、canonical/owned/allocator/编译资源范围及初始化成本分类见 [M6 profile](../configs/agent_measurement_m6.json)。固定 W 的三组变化 activation 加首组重放只有 CPU correctness 验证；GPU latency/memory 为 NOT VALIDATED。不能用此 profile 覆盖或重解释 M5 实测数据。
