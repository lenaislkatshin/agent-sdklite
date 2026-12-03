# agent-sdklite

基于 `agent-looplite` 的轻量 Python Agent SDK，对齐 Pi `packages/coding-agent` 的核心 SDK 能力。

只依赖 `agent-looplite` 与 Python 标准库。6 个模块均可独立导入，也可通过 `AgentSDK` 装配为标准的 `agent_looplite.Agent` 或 `AgentLoopConfig`，不接管业务应用的路由与数据库。

## 包含模块

| 模块 | 能力 |
|---|---|
| `hooks` | 多钩子组合器（覆盖 5 个循环钩子，支持按工具名过滤），另提供独立的 `compose_on_payload` 串联连接器 `on_payload` |
| `skills` | `SKILL.md` 显式扫描与校验、`<available_skills>` 渐进披露、防越界 `load_skill` 工具与 `/skill:<name>` 展开 |
| `prompts` | Markdown 提示词模板、Pi 风格位置参数替换、前缀缓存友好的系统提示拼装 |
| `compact` | 工具大输出头尾截断、token 估算与显式 LLM 摘要压缩 |
| `session` | 异步 `SessionStore` 协议、内存与 JSONL 树状会话、分支切换、`fork()`、压缩快照落盘与上下文重建 |
| `runtime` | 进程内子 agent 工具包装（`subagent_tool`）与 `AgentSDK` 薄装配器 |

## 快速上手

> 下方示例使用了 `agent_looplite.tool` 装饰器，需同时安装可选依赖 `agent-looplite[pydantic]`；不装 `pydantic` 时可直接构造 `agent_looplite.AgentTool`。

```python
import os
from agent_looplite import ChatCompletionsClient, tool
from agent_sdklite import (
    AgentSDK,
    HookRegistry,
    compose_on_payload,
    load_skills,
    tool_output_truncation_hook,
)


@tool
async def search_docs(query: str) -> str:
    """检索文档。"""
    return f"关于 {query} 的检索结果"


async def tag_request(body: dict) -> dict:
    return {**body, "user": "demo"}


model = ChatCompletionsClient(
    base_url="https://api.deepseek.com",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    model="deepseek-chat",
    on_payload=compose_on_payload(tag_request),
)

skills = load_skills(["./skills"]).skills
hooks = HookRegistry().on_after_tool_call(
    tool_output_truncation_hook(max_lines=200, max_bytes=20_000)
)

sdk = AgentSDK(
    model=model,
    system_prompt="只依据检索到的资料回答。",
    skills=skills,
    hooks=hooks,
    tools=[search_docs],
)

agent = sdk.create_agent(dynamic_sections=["当前日期：2026-12-03"])
result = await agent.prompt(sdk.expand_input("查询最新规范"))
print(agent.state.messages[-1].text)
```

服务端无状态调用场景，用 `sdk.build_context()` 与 `sdk.build_config()` 直接传给 `agent_looplite.agent_loop()`；需要树状会话持久化与回合间 LLM 摘要压缩时，配合 `SessionManager.open()`、`mgr.estimate_context_tokens()` 和 `mgr.compact(model=...)` 使用。

## 文档与开发

- 接口与 Pi 差异对照：`docs/design.md`
- 定位与边界：`CLAUDE.md`

```bash
uv sync
uv run ruff format . && uv run ruff check .
uv run pytest -q
```
