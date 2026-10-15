# M8：C2 Mock 与独立 API gateway

本轮只执行 CPU 和假 HTTP 响应。真实模型、endpoint、token/费用上限和凭据方式尚未批准；GPU 也未授权或执行。配置不是授权。

独立用户级环境：

```bash
python -m venv .venv-m8
.venv-m8/bin/python -m pip install -r configs/api_gateway_m8_requirements.lock
```

固定 OpenAI SDK2.53.0、HTTPX0.28.1 和完整依赖锁；旧 `.venv-m7`、量化环境和 HPC 环境不变。复用固定 Meta `OpenAICompatibleProvider.get_response/_build_api_params`，仅覆盖显式 client 注入、token 上限和经批准的 sampling。只支持 HTTPS `/v1/chat/completions` 的兼容接口；不声称已支持 Anthropic、Azure 特定路径或全部模型参数。

SDK 默认支持自动重试、超时和自定义 transport；本实现显式指定 timeout、`max_retries=0`、不跟随重定向且 `trust_env=False`，防止请求数和凭据路由不受控。[官方 Python SDK 文档](https://developers.openai.com/api/reference/python)。实际固定 SDK 的行为另经源码/假 HTTP 测试，不以当前文档替代版本证据。

## 本地验收

```bash
PYTHONPATH=src python -m c1c2_prototype.meta_integration --task C2 \
  --agent-runtime .venv-m7 --output artifacts/NEW_C2_MOCK
PYTHONPATH=src python -m c1c2_prototype.meta_integration --task C2 \
  --config configs/meta_agent_m8_http.json --agent-runtime .venv-m7 \
  --gateway-runtime .venv-m8 --output artifacts/NEW_C2_HTTP_MOCK
M6_REAL_ISOLATION=1 M7_REAL_ISOLATION=1 M8_REAL_ISOLATION=1 \
  M7_AGENT_RUNTIME="$PWD/.venv-m7" M8_AGENT_RUNTIME="$PWD/.venv-m7" \
  M8_GATEWAY_RUNTIME="$PWD/.venv-m8" python -m pytest -q
```

Meta coordinator 和 candidate 继续禁网。SDK 假响应在第三个独立、同样禁网的 gateway namespace 内运行，没有 DNS/HTTP 外发。真实 SDK 请求格式/解析、synthetic usage 和失败处理会被执行；synthetic transport 请求数与真实 API 请求数不同，不能把它们当真实模型成绩。

C2 的公开手算测试见 [visible_c2_m8.py](../pilot/visible_c2_m8.py)：`amax=127,sA=1,RNE(.75)=1`，目标1，直接 FP16 linear 得.75。隐藏序列独立构造，并经原 reference/oracle 检查，不把该公开 expected 当隐藏答案。runtime quantization 与变化 activation 均在 run；所有数值仍用原2-ULP gate，compressed admission 独立且默认为 unknown。

parent 从公开 task/可见测试、已经收到的 source 和自己的 sanitized feedback 重建原 history prompt；API 请求必须逐字匹配。未知字段、任意 endpoint、raw evaluator logs 或额外 hidden 文本被拒绝。没有将 coordinator 的网络直接打开。API 错误会终止原上游工作流，不触发 Relay、其他模型或 Mock fallback。

## 单次真实 API smoke：默认关闭

```bash
PYTHONPATH=src python -m c1c2_prototype.api_gateway
```

默认只输出 prepared-only，不读取配置/key/FD，不启动 SDK、网络或子进程。后续经独立批准才可使用以下模板；**本轮不执行**：

```bash
PYTHONPATH=src python -m c1c2_prototype.api_gateway --execute-real-api \
  --config REVIEWED_API_CONFIG.json --approval EXPLICIT_SINGLE_CALL_APPROVAL.json \
  --gateway-runtime .venv-m8 --credential-fd 3 \
  --ledger PRIVATE_APPROVED_LEDGER.json --output NEW_API_SMOKE_OUTPUT
```

FD3 须由用户批准的 secret manager/可信启动器直接提供。不要在命令参数、shell history、prompt、配置、日志或 Git 中填写 key；本轮不提供或读取实际凭据。可信 API 启动器只将已有 FD 转给 bubblewrap，不读取 bytes；bubblewrap 将其变成仅 gateway 可见的私有只读文件 `/credential`。coordinator/candidate 不继承该 FD 或该挂载。真实模式转交成功后父侧关闭 FD，调用者不得复用该描述符。启动器属于凭据信任链，不能把这种转交称为对已被攻破可信 parent 的能力隔离证明。

真正网络只在单独 gateway 中通过 `--share-net` 开启，且 transport 锁定一个经批准的 HTTPS origin/path，无代理/环境回退或重定向。gateway 只挂载 runtime、固定上游和自身 bootstrap，不挂载研究包、fixtures/targets、Agent workspace 或结果目录。禁用上游 SDK response logging；错误只返回固定分类，不返回 body/traceback。返回内容和元信息中检测 literal、base64、hex、URL 编码形式的合成/实际 credential；这是实测覆盖，不是所有编码的信息流形式证明。真实 endpoint 与可信 gateway 仍须受审查。

用户需先填写 [待批准配置](../configs/api_smoke_m8.json)。approval 的 `scope` 必须等于可信 `smoke_scope(config)`，包含 provider/model/endpoint/token、当前 parent/gateway源码、公开 smoke 文本和 SDK lock hashes；还需唯一 approval ID、UTC 到期时间、独立授权说明和绑定 ledger 路径 hash。

费用必须有正值上限，以及有来源的 provider spending guard 或经人工审查的最坏情形单请求报价（包含输入、输出和可能的 reasoning 成本），证据文件 hash 与 bound 一并审核。该 quote 是准入依据，不是测得账单；程序不会凭不完整 usage/未知价格声称实现 provider 级硬扣费封顶。无法建立可信上界就保持阻塞。没有实际账单时 cost 始终 not_measured/null。

账本在启动/import/API 请求前原子预约，最多一个真实请求，失败或未知发送状态保持 reserved；不能换 output/ledger 重用同一 approval。SDK重试为0，不自动恢复发送。模型响应分别记录请求 model、返回 model/fingerprint、usage、请求次数和来源；若 provider 不提供不可变版本，保留未知，不假称已固定快照。smoke 只验证连接，不启动 Agent 轨迹。

## H100 与首条 Pilot

保留 [M7 H100 入口](meta_agent_integration.md) 默认关闭及原600秒/120秒边界。M8只用既有只读证据审查，未 SSH 或新查卡。已审核 source 的路径也需新授权、实际 namespace/device/runtime/cleanup 验收；不能继承 M5 人工实验或 CPU tests 成为 GPU sandbox 证明。

未知 GPU candidate 的 native policy、device/control/UVM 范围、cgroup/host memory/PID/文件限制及独立 device immutability 仍未验证。最低替代是逐提交人工审查，或管理员批准的独占可回收节点/VM及资源限制；只独占一张卡不自动隔离共享 host/driver 风险。

[Pilot 配置](../configs/real_pilot_m8.json) 准备一条 C2、C1另作独立 control：7探索＋1原样最终，1800秒 search、600秒 GPU-worker及末120秒保留。它是版本化启动规范，当前不可启动真实 GPU Agent；尚缺未知 native 执行批准、H100实测和实时 gateway/已验收 GPU evaluator 的小量接线。现有可执行入口是 CPU Mock 和单次 API smoke，不冒称已有已验收的全自动真实 GPU runner。若剩余阻塞属于权限/资源政策，先由管理员和团队解决，不继续堆模拟代码。
