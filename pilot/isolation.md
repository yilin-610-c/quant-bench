# 启动门槛：本地 CPU 与未来 H100 必须分开验收

M6 提供本地 bubblewrap CPU 执行路径；研究 runner 仍服务受控候选，不能作为任意 Agent 代码的隔离边界。namespace 不可用时拒绝启动，不退回普通 subprocess。

本地边界只挂载只读 runtime、公开 api、只读 submission 和当前调用输入目录。使用独立 user/mount/PID/network namespace、清空环境、不挂载 GPU 节点。trusted parent 持有 fixtures、expected、oracle 和结果目录；prepare 完成后才交付当前 activation，后续调用值不提前挂载。

IPC 是有界 length-prefixed JSON 状态加固定 shape/dtype 的共享数值文件，不使用 pickle。parent 固定文件描述符，独立读取 Y 并应用原 2-ULP gate、核对输入字节。候选写出的 pass、结果文件或自由文本无判定权。日志有界且不作为反馈。

候选状态、release、指针和编译产物仍是非可信声明。父进程观察退出及已发现子进程清理；不能据自报 telemetry 证明任意 native 代码执行过 release、某个编译产物确实运行、所有 stream 已回接，或没有隐藏权重展开。compressed admission 分别保留 passed_review / failed_review / unknown。

正式启动仍须逐项取得真实范围证据：

1. Agent 进程自身只能访问导出包及自身 workspace；模型/API 凭据不进入 candidate namespace。
2. 在获授权 H100 上验证 inputs-only 数据交付、设备节点范围、失败清理和 evaluator GPU 计账。
3. 独立核验未知 candidate 的 stream/性能资格、压缩执行准入；不得继承人工 candidate 的仪器证据。
4. 明确 model ID/version、provider、上游固定 commit、反馈条件、source/evaluation identity。
5. 每轨迹持久化 7 次探索＋1 次原样 source 最终验证；预留最终 120 秒 search/GPU-worker 额度；未结算用量阻塞后续请求。

这些 GPU/模型条件在 M6 NOT VALIDATED，全局 ready 保持 false。本实现不提供 cgroup 级内存/进程数量/磁盘配额或抵御内核漏洞的完整保证；现有 namespace 和有限资源限制不能代替未来部署审查。本轮不启动真实 Agent。
