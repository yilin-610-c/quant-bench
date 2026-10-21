# M9 网络故障排查与显式本地代理

2026-10-21。第一次真实 smoke 保留为超时、执行/计费状态未知；没有重置其 ledger、输出或启动标记。

在新的 ignored run 下进行无凭据诊断：主机与 Gateway 相同的 namespace 均通过 DNS 查询，但仅得到一个 IPv6 地址，IPv4 查询失败，TCP connect 在六秒内超时，没有完成 TLS。在同一 namespace 中显式通过当前本机 HTTP 代理建立 CONNECT，随后对 `api.openai.com` 的 TLS 证书/主机名校验通过，约 0.44 秒完成。没有向源站发送 HTTP 请求，也没有读取真实 Key。这支持直连网络/DNS 路径是当前故障原因；此前错误未保留底层 timeout phase，不能回溯证明那次具体阻塞在哪一层，更不能据此判断 Key 是否有效。

Gateway 默认仍直连且 `trust_env=False`。新增可选 `transport_proxy_url`，只允许无认证、无路径/查询/fragment、带明确端口的 HTTP loopback 地址；不读取环境代理。代理配置参与 config/scope hash，旧 approval 不能用于新路由。HTTPS 目标、证书校验、请求体、SDK/transport retries=0 和 FD 注入机制不变。

失败记录新增受限诊断：HTTP status 整数与 connect/read/write/pool timeout 枚举；不保存异常消息、请求头或服务器错误文本。真实 SDK 的内存 HTTP transport 测试验证成功、401、四种 timeout、无重试、原请求体和错误脱敏；网络关闭的真实 namespace 测试验证配置、合成 FD 和日志隔离。任何真实模型调用结果另记在新的 execution 证据中，不能从 Mock 或 TLS 握手推断成功。

本地完整 CPU 回归为 388 passed、32 skipped（包括未启用的 namespace）；显式启用现有 runtime 后，Luna 与 transport 两组共 59 passed，其中九项在真实的网络关闭 namespace 下运行，全部使用合成密钥与 Mock HTTP。没有发送真实模型请求。

用户随后授权再作一次同范围尝试；必须建立新的 approval/source/config/ledger 身份，保留旧请求未知状态。本地 Key 收集器只在用户自己的交互终端运行。再次失败或状态未知仍不自动重试。不运行 GPU、Agent 或安装依赖；本地修复未自动推送或合并。
