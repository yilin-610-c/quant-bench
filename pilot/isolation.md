# Future launch gate — 尚未验收，禁止宣称已可启动

本轮不构建 sandbox。未来 operator 必须逐项验证并保留 receipt：

1. agent tools 只能访问导出树及自身工作区，不能访问完整仓库、人工 candidate、baseline、历史 artifacts 或 evaluator 源码。
2. candidate worker 收到 inputs-only 数据，不得直接收到研究 harness 的 NPZ fixture；其中可能包含 expected outputs。
3. scalar oracle、reference、expected targets 和 parent evaluator 文件不在 candidate 可访问的文件系统、Python path、process view 或 network service 中。隔离到独立受限环境后再验证，不能仅依靠 import 约定。
4. GPU 只由受控 evaluator 分配、逐 attempt/trajectory 计账；agent 不直接访问未计账 GPU。timeout/失败及资源状态也要记录。
5. 固定 model ID/version、工具版本、任务/反馈/policy hashes、预算和隐藏 fixture manifest。任一项未知，launch readiness 为 false。

禁止把本文件当作已完成验收的证据。首次运行轨迹前仍须实际部署检查及单独资源授权；本轮不提供恶意代码安全承诺。
