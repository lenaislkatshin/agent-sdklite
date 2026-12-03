from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_looplite import (
    Agent,
    AgentTool,
    AgentToolResult,
    AssistantMessage,
    RunLimits,
    TextContent,
    ToolCall,
    ToolExecutionUpdate,
    Usage,
    UserMessage,
    agent_loop,
)
from agent_looplite.testing import ScriptedModel, call, error_reply, text_reply, tool_reply

from agent_sdklite import (
    AgentSDK,
    HookRegistry,
    PromptTemplate,
    load_skills,
    subagent_tool,
    tool_output_truncation_hook,
)


async def test_subagent_tool_progress_error_limits_and_cancellation() -> None:
    async def lookup(tool_call_id: str, params: dict[str, Any], on_update: Any) -> AgentToolResult:
        return AgentToolResult.of(f"查到:{params['k']}")

    sub_tool = AgentTool(
        name="lookup",
        description="查找",
        parameters={"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]},
        execute=lookup,
    )
    sub_model = ScriptedModel(
        [
            AssistantMessage(
                (TextContent("我先去查一下..."), ToolCall("c1", "lookup", {"k": "GDP"})), "tool_use"
            ),
            text_reply("子任务结论：100", usage=Usage(input=20, output=10, total_tokens=30)),
        ]
    )
    researcher = subagent_tool(
        name="researcher",
        description="执行子调研任务。",
        model=sub_model,
        system_prompt="你是调研助手。",
        tools=[sub_tool],
    )

    parent_model = ScriptedModel(
        [
            tool_reply(call("researcher", {"task": "查一下 GDP", "context": "2025年"})),
            text_reply("汇总完成"),
        ]
    )
    updates: list[Any] = []
    parent = Agent(model=parent_model, tools=[researcher])
    parent.subscribe(
        lambda ev: (
            updates.append(ev.partial_result) if isinstance(ev, ToolExecutionUpdate) else None
        )
    )
    await parent.prompt("帮我调研")

    tool_msg = next(m for m in parent.state.messages if m.role == "tool_result")
    assert tool_msg.is_error is False
    # 仅返回最终答复，不拼入中间过渡话。
    assert tool_msg.content[0].text == "子任务结论：100"
    assert tool_msg.details["usage"]["total_tokens"] == 30
    assert any(u.get("event") == "tool_start" and u.get("tool_name") == "lookup" for u in updates)

    # 子 agent 触达 max_model_requests 且前面有中间发言时，必须返回 is_error=True 并标明原因。
    capped_sub = subagent_tool(
        name="capped",
        description="轮次受限",
        model=ScriptedModel(
            [
                AssistantMessage(
                    (TextContent("我去核实一下"), ToolCall("c1", "lookup", {"k": "x"})), "tool_use"
                ),
                text_reply("never"),
            ]
        ),
        tools=[sub_tool],
        limits=RunLimits(max_model_requests=1),
    )

    async def noop_upd(x: Any) -> None:
        return None

    capped_res = await capped_sub.execute("tc1", {"task": "核实"}, noop_upd)
    assert capped_res.is_error is True
    assert "max_model_requests" in capped_res.content[0].text
    assert "我去核实一下" in capped_res.content[0].text

    # 最终回复因 length 截断时必须标为 is_error=True，不把半截输出当成最终结论。
    truncated_sub = subagent_tool(
        name="truncated",
        description="输出被截断",
        model=ScriptedModel([AssistantMessage((TextContent("只完成第一部分"),), "length")]),
    )
    trunc_res = await truncated_sub.execute("tc2", {"task": "生成报告"}, noop_upd)
    assert trunc_res.is_error is True
    assert "length" in trunc_res.content[0].text
    assert "只完成第一部分" in trunc_res.content[0].text

    # 最终回复为空时不能回退成工具调用前的过渡话，应如实返回无输出提示。
    empty_final_sub = subagent_tool(
        name="empty_final",
        description="最终空回复",
        model=ScriptedModel(
            [
                AssistantMessage(
                    (TextContent("我先去核实"), ToolCall("c1", "lookup", {"k": "x"})), "tool_use"
                ),
                AssistantMessage((), "stop"),
            ]
        ),
        tools=[sub_tool],
    )
    empty_res = await empty_final_sub.execute("tc3", {"task": "核实"}, noop_upd)
    assert empty_res.is_error is False
    assert "我先去核实" not in empty_res.content[0].text
    assert "finished without output" in empty_res.content[0].text

    # 子 agent 失败应转为 is_error=True 回传父 agent。
    failing_sub = subagent_tool(
        name="broken", description="会失败", model=ScriptedModel([error_reply("gateway down")])
    )
    p2 = Agent(
        model=ScriptedModel([tool_reply(call("broken", {"task": "t"})), text_reply("已处理")]),
        tools=[failing_sub],
    )
    await p2.prompt("试一下")
    err_msg = next(m for m in p2.state.messages if m.role == "tool_result")
    assert err_msg.is_error is True and "gateway down" in err_msg.content[0].text

    # 父 agent 取消时，取消信号向下透传给子循环。
    slow_sub = subagent_tool(
        name="slow",
        description="慢子任务",
        model=ScriptedModel([text_reply("abcdef")], stream=True, chunk_size=1, delay=0.1),
    )
    p3 = Agent(
        model=ScriptedModel([tool_reply(call("slow", {"task": "wait"})), text_reply("never")]),
        tools=[slow_sub],
    )
    task = asyncio.create_task(p3.prompt("开始"))
    await asyncio.sleep(0.05)
    p3.abort()
    res3 = await task
    assert res3.reason == "aborted"


async def test_agent_sdk_end_to_end_and_stateless_loop(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "sql-guide"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: sql-guide\ndescription: SQL 查询规范\n---\n\n只写 SELECT 语句。\n",
        encoding="utf-8",
    )
    manual_dir = tmp_path / "manual_only" / "hidden"
    manual_dir.mkdir(parents=True)
    (manual_dir / "SKILL.md").write_text(
        "---\nname: hidden\ndescription: 仅手动\ndisable-model-invocation: true\n---\n正文\n",
        encoding="utf-8",
    )
    skills = load_skills([tmp_path / "skills"]).skills
    manual_skills = load_skills([tmp_path / "manual_only"]).skills

    async def big_query(
        tool_call_id: str, params: dict[str, Any], on_update: Any
    ) -> AgentToolResult:
        return AgentToolResult.of("\n".join(f"row-{i}" for i in range(30)))

    query_tool = AgentTool(
        name="query", description="查数", parameters={"type": "object"}, execute=big_query
    )
    custom_load_skill = AgentTool(
        name="load_skill", description="自定义", parameters={"type": "object"}, execute=big_query
    )
    hooks = HookRegistry().on_after_tool_call(
        tool_output_truncation_hook(max_lines=5, max_bytes=1024), tools={"query"}
    )
    templates = (PromptTemplate(name="ask", description="提问模板", content="请按规范回答：$1"),)

    model = ScriptedModel(
        [
            tool_reply(call("load_skill", {"skill_name": "sql-guide"})),
            tool_reply(call("query", {})),
            text_reply("最终答复"),
        ],
        stream=False,
    )

    sdk = AgentSDK(
        model=model,
        system_prompt="你是助手。",
        skills=skills,
        templates=templates,
        hooks=hooks,
        tools=[query_tool],
    )

    # extra_tools 覆盖同名 load_skill 时不能产生重复工具名。
    override_tools = sdk.effective_tools(extra_tools=[custom_load_skill])
    assert [t.name for t in override_tools] == ["query", "load_skill"]

    # 全部 skill 均禁用模型调用时，不自动挂载无用的 load_skill 工具。
    manual_sdk = AgentSDK(model=model, skills=manual_skills)
    assert manual_sdk.effective_tools() == ()

    expanded = sdk.expand_input("/ask 本月指标")
    assert expanded == "请按规范回答：本月指标"

    agent = sdk.create_agent(dynamic_sections=["当前日期：2026-12-03"])
    result = await agent.prompt(expanded)

    assert result.reason == "completed"
    sys_msg = model.contexts[0].messages[0]
    assert sys_msg.content.startswith("你是助手。")
    assert "<available_skills>" in sys_msg.content
    assert sys_msg.content.endswith("当前日期：2026-12-03")
    query_result = next(
        m for m in result.messages if m.role == "tool_result" and m.tool_name == "query"
    )
    assert "工具输出已截断" in query_result.content[0].text
    assert result.messages[-1].text == "最终答复"

    # 无状态 agent_loop 装配。
    stateless_model = ScriptedModel([text_reply("无状态答复")])
    stateless_sdk = AgentSDK(model=stateless_model, system_prompt="基础提示。", skills=skills)
    stream = agent_loop(
        [UserMessage.of("你好")],
        stateless_sdk.build_context(dynamic_sections=["请求号：T1"]),
        stateless_sdk.build_config(),
    )
    res = await stream.result()
    assert res.reason == "completed"
    sys_prompt = stateless_model.contexts[0].messages[0].content
    assert "<available_skills>" in sys_prompt
    assert sys_prompt.endswith("请求号：T1")
