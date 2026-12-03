from __future__ import annotations

from typing import Any

import pytest
from agent_looplite import (
    AfterToolCallContext,
    AfterToolCallResult,
    Agent,
    AgentMessage,
    AgentTool,
    AgentToolResult,
    BeforeToolCallContext,
    BeforeToolCallResult,
    CustomMessage,
    SystemMessage,
    TextContent,
    TurnContext,
    UserMessage,
)
from agent_looplite.testing import ScriptedModel, call, text_reply, tool_reply

from agent_sdklite import HookRegistry, HookSet, compose_hooks, compose_on_payload


def _echo_tool(name: str = "echo") -> AgentTool:
    async def execute(tool_call_id: str, params: dict[str, Any], on_update: Any) -> AgentToolResult:
        return AgentToolResult.of(f"{name}:{params['text']}", details={"raw": params["text"]})

    return AgentTool(
        name=name,
        description="回显输入。",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        execute=execute,
    )


async def test_before_tool_call_short_circuit_and_tool_filter() -> None:
    seen: list[str] = []

    async def allow_log(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        seen.append(f"first:{ctx.tool_call.name}")
        return None

    async def block_danger(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        seen.append(f"second:{ctx.tool_call.name}")
        return BeforeToolCallResult(block=True, reason="禁止执行")

    async def never_reached(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        seen.append(f"third:{ctx.tool_call.name}")
        return None

    registry = (
        HookRegistry()
        .on_before_tool_call(allow_log)
        .on_before_tool_call(block_danger, tools={"danger"})
        .on_before_tool_call(never_reached, tools={"danger"})
    )
    hooks = registry.build()

    model = ScriptedModel(
        [
            tool_reply(call("safe", {"text": "ok"}), call("danger", {"text": "boom"})),
            text_reply("done"),
        ]
    )
    agent = Agent(
        model=model,
        tools=[_echo_tool("safe"), _echo_tool("danger")],
        tool_execution="sequential",
        **hooks.loop_kwargs(),
    )
    await agent.prompt("run")

    assert seen == ["first:safe", "first:danger", "second:danger"]
    tool_results = [m for m in agent.state.messages if m.role == "tool_result"]
    assert [m.is_error for m in tool_results] == [False, True]
    assert tool_results[1].content[0].text == "禁止执行"


async def test_hook_set_loop_kwargs_applies_tools_filter_and_rejects_bare_str() -> None:
    seen: list[str] = []

    async def block_only_danger(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        seen.append(ctx.tool_call.name)
        return BeforeToolCallResult(block=True, reason="blocked")

    direct = HookSet(before_tool_call=block_only_danger, tools={"danger"})
    model = ScriptedModel([tool_reply(call("safe", {"text": "ok"})), text_reply("done")])
    agent = Agent(model=model, tools=[_echo_tool("safe")], **direct.loop_kwargs())
    await agent.prompt("go")
    assert seen == []

    with pytest.raises(TypeError, match="不能是单个字符串"):
        HookRegistry().on_before_tool_call(block_only_danger, tools="danger")  # type: ignore[arg-type]


async def test_after_tool_call_chaining_and_unset_details() -> None:
    async def append_tag(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        text = ctx.result.content[0].text
        return AfterToolCallResult(content=(TextContent(f"{text}|tag1"),))

    async def clear_details(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        assert ctx.result.content[0].text.endswith("|tag1")
        return AfterToolCallResult(details=None, terminate=True)

    hooks = compose_hooks(
        HookSet(after_tool_call=append_tag, tools={"echo"}),
        HookSet(after_tool_call=clear_details, tools=lambda n: n.startswith("ec")),
    )
    model = ScriptedModel([tool_reply(call("echo", {"text": "hi"}))])
    agent = Agent(model=model, tools=[_echo_tool()], **hooks.loop_kwargs())
    result = await agent.prompt("go")

    assert result.reason == "terminated"
    tool_msg = next(m for m in result.messages if m.role == "tool_result")
    assert tool_msg.content[0].text == "echo:hi|tag1"
    assert tool_msg.details is None


async def test_transform_context_and_default_convert_to_llm() -> None:
    async def add_note_1(messages: tuple[AgentMessage, ...]) -> list[AgentMessage]:
        return [SystemMessage("note-1"), *messages]

    async def add_note_2(messages: tuple[AgentMessage, ...]) -> list[AgentMessage]:
        return [*messages, UserMessage.of("note-2")]

    hooks = compose_hooks(
        HookSet(transform_context=add_note_1),
        HookSet(transform_context=add_note_2),
    )
    assert hooks.convert_to_llm is None

    model = ScriptedModel([text_reply("ok")])
    agent = Agent(
        model=model,
        messages=[CustomMessage("ui_card", {"id": 1})],
        **hooks.loop_kwargs(),
    )
    await agent.prompt("hello")

    sent = model.contexts[0].messages
    assert isinstance(sent[0], SystemMessage) and sent[0].content == "note-1"
    assert isinstance(sent[-1], UserMessage) and sent[-1].content[0].text == "note-2"
    assert all(m.role != "custom" for m in sent)


async def test_finish_turn_runs_all_hooks_and_end_beats_continue() -> None:
    ran: list[str] = []

    async def want_end(ctx: TurnContext) -> str:
        ran.append("end")
        return "end"

    async def want_continue(ctx: TurnContext) -> str:
        ran.append("continue")
        return "continue"

    async def audit_after(ctx: TurnContext) -> None:
        ran.append("audit")
        return None

    hooks = compose_hooks(
        HookSet(finish_turn=want_end),
        HookSet(finish_turn=want_continue),
        HookSet(finish_turn=audit_after),
    )
    model = ScriptedModel([text_reply("first"), text_reply("second")])
    agent = Agent(model=model, **hooks.loop_kwargs())
    result = await agent.prompt("hi")

    assert result.reason == "finish_turn"
    assert len(model.contexts) == 1
    assert ran == ["end", "continue", "audit"]


async def test_compose_on_payload() -> None:
    async def add_a(body: dict[str, Any]) -> dict[str, Any]:
        return {**body, "a": 1}

    async def noop(body: dict[str, Any]) -> None:
        return None

    async def add_b(body: dict[str, Any]) -> dict[str, Any]:
        return {**body, "b": body["a"] + 1}

    composed = compose_on_payload(add_a, noop, add_b)
    assert composed is not None
    out = await composed({"model": "x"})
    assert out == {"model": "x", "a": 1, "b": 2}
