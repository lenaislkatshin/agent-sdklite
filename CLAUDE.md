# CLAUDE.md

`agent-sdklite` 是建在 `agent-looplite` 之上的轻量 Python Agent SDK：提供多钩子组合、Skills 渐进披露、提示词模板、工具输出截断与摘要压缩、轻量树状会话存储，以及子 agent 工具包装与薄装配器。导入名是 `agent_sdklite`。接口见 `docs/design.md`，改接口时同时改它。

## 定位

- 本库建在 `agent-looplite`（对应 Pi `packages/agent`）之上，核心模块的语义与结构对齐 Pi `packages/coding-agent` SDK 层（钩子组合规则参考 `pi-python`）。和 Pi 不一样的地方如实写在 `docs/design.md`“与 Pi 的差异”。不复制 Pi 和 `pi-python` 的代码。
- 定位是通用、按需取用的轻量 SDK，不内置针对特定厂商网关或具体业务项目的补丁，也不接管应用入口。每个模块都可以独立导入使用，也可以通过 `AgentSDK` 组装成标准的 `agent_looplite.Agent` 或 `AgentLoopConfig`。
- 运行期只依赖 `agent-looplite` 与 Python 标准库，不引入重型外部框架、数据库驱动或协议客户端。

## 分层

| 模块 | 负责 |
|---|---|
| `hooks` | 组合多组循环钩子（5 个 `AgentLoopConfig` 钩子，支持按工具名过滤），另提供独立的 `compose_on_payload` 串联连接器 `on_payload` |
| `skills` | 按 Agent Skills 规范显式扫描 `SKILL.md`、生成 `<available_skills>` 渐进披露目录、防越界 `load_skill` 工具与 `/skill:<name>` 展开 |
| `prompts` | 扫描 Markdown 提示词模板、Pi 风格位置参数替换、前缀缓存友好的系统提示拼装 |
| `compact` | 工具大输出头尾截断、消息 token 估算与调用 `ModelClient` 的显式 LLM 摘要压缩 |
| `session` | 异步 `SessionStore` 协议、内存与 JSONL 树状会话存储、分叉、压缩落盘与压缩边界 token 估算 |
| `runtime` | 进程内 `subagent_tool` 包装与 `AgentSDK` 薄装配器 |

## 首版不做

- TUI、CLI、FastAPI 路由和具体业务的 SSE 信封协议。
- 内置 `bash`/`read`/`edit`/`write` 等本地执行工具和沙箱。
- 多厂商模型连接器、OAuth、MCP 客户端、PostgreSQL/Redis 驱动。
- 特定网关重试/超时补丁与业务应用进程内抢占注册表（由宿主业务层按需包装）。
- 隐式扫描宿主机全局目录（`skills` 和 `prompts` 必须由调用方显式传路径）。
- 运行期加载并执行外部不受信插件脚本。

## 验证

- 单元测试全部离线运行，使用 `agent_looplite.testing.ScriptedModel`，不调真实模型。
- 改动任何模块后，运行格式化、静态检查与全量测试。

## 开发

```bash
uv sync
uv run ruff format . && uv run ruff check .
uv run pytest -q
```

ruff 放开了 `RUF001` 到 `RUF003`：中文注释按规范使用全角标点。
