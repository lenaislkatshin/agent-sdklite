# agent-sdklite

基于 [agent-looplite](https://github.com/lenaislkatshin/agent-looplite) 的轻量 Python Agent SDK，对齐 Pi `packages/coding-agent` 的核心 SDK 能力。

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

## 安装

需要 Python 3.11 或更高版本、Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在自己的项目里添加依赖：

```bash
uv add git+https://github.com/lenaislkatshin/agent-sdklite.git@v0.1.0
```

试跑下方示例或开发本仓库时，克隆源码并按锁文件安装：

```bash
git clone https://github.com/lenaislkatshin/agent-sdklite.git
cd agent-sdklite
uv sync --locked
```

`uv` 会从 GitHub 安装 `agent-looplite` 的 `v0.1.2` 对应提交。

## 快速上手

将下面的代码保存为 `demo.py`，设置 `DEEPSEEK_API_KEY` 环境变量后运行 `uv run --locked demo.py`。示例调用 [DeepSeek API](https://api-docs.deepseek.com/)，并用 `@tool` 注册平方计算工具。默认安装的开发依赖包含该装饰器所需的 `pydantic`。

```python
import asyncio
import os

from agent_looplite import AssistantMessage, ChatCompletionsClient, tool
from agent_sdklite import (
    AgentSDK,
    HookRegistry,
    compose_on_payload,
    load_skills,
    tool_output_truncation_hook,
)


@tool
async def square(number: int) -> str:
    """计算整数的平方。"""
    return str(number * number)


async def limit_output(body: dict) -> dict:
    return {**body, "max_tokens": 256}


async def main() -> None:
    async with ChatCompletionsClient(
        base_url="https://api.deepseek.com",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        model="deepseek-flash",
        settings={"thinking": {"type": "disabled"}},
        on_payload=compose_on_payload(limit_output),
    ) as model:
        sdk = AgentSDK(
            model=model,
            system_prompt="使用工具完成计算，然后简洁地回答。",
            skills=load_skills(["./skills"]).skills,
            hooks=HookRegistry().on_after_tool_call(
                tool_output_truncation_hook(max_lines=200, max_bytes=20_000)
            ),
            tools=[square],
        )

        agent = sdk.create_agent()
        result = await agent.prompt(sdk.expand_input("17 的平方是多少？"))
        reply = result.messages[-1]
        assert isinstance(reply, AssistantMessage)
        if reply.error_message:
            raise RuntimeError(reply.error_message)
        print(reply.text)


if __name__ == "__main__":
    asyncio.run(main())
```

`./skills` 是可选目录，可以放入自己的 `SKILL.md`。应用也可以直接构造 `agent_looplite.AgentTool`，无需安装 `pydantic`。

服务端无状态调用场景，用 `sdk.build_context()` 与 `sdk.build_config()` 直接传给 `agent_looplite.agent_loop()`；需要树状会话持久化与回合间 LLM 摘要压缩时，配合 `SessionManager.open()`、`mgr.estimate_context_tokens()` 和 `mgr.compact(model=...)` 使用。

## 文档与开发

- [接口与 Pi 差异对照](docs/design.md)
- [定位与边界](AGENTS.md)
- [MIT 许可证](LICENSE)

```bash
uv run ruff format . && uv run ruff check .
uv run pytest -q
```
