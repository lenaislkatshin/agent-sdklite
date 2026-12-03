from __future__ import annotations

from typing import Any

import pytest
from agent_looplite import (
    Agent,
    AgentMessage,
    AgentTool,
    AgentToolResult,
    AssistantMessage,
    ModelContext,
    StreamDone,
    SystemMessage,
    TextContent,
    ThinkingContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_looplite.testing import ScriptedModel, call, error_reply, text_reply, tool_reply

from agent_sdklite import (
    apply_compaction_summary,
    estimate_context_tokens,
    find_cut_point,
    format_size,
    message_chars,
    serialize_conversation,
    summarize_messages,
    tool_output_truncation_hook,
    truncate_head,
    truncate_tail,
)


def test_truncate_head_and_tail_utf8_and_trailing_newline_boundaries() -> None:
    assert format_size(512) == "512B"
    assert format_size(2048) == "2.0KB"
    assert format_size(2 * 1024 * 1024) == "2.0MB"

    lines = "\n".join(f"line-{i}" for i in range(10))
    head = truncate_head(lines, max_lines=3, max_bytes=1024)
    assert head.truncated is True
    assert head.truncated_by == "lines"
    assert head.content == "line-0\nline-1\nline-2"

    first_too_long = truncate_head("a" * 50 + "\nb", max_lines=10, max_bytes=10)
    assert first_too_long.first_line_exceeds_limit is True
    assert first_too_long.content == ""

    # 仅末尾换行导致总字节超限时，truncated_by 必须归因于 bytes 而非 lines。
    trailing_nl = truncate_head("abc\n", max_lines=1, max_bytes=3)
    assert trailing_nl.truncated is True
    assert trailing_nl.truncated_by == "bytes"
    assert trailing_nl.content == "abc"

    tail = truncate_tail(lines, max_lines=2, max_bytes=1024)
    assert tail.truncated is True
    assert tail.content == "line-8\nline-9"

    # 尾截断单行超限且含多字节中文时，必须按合法 UTF-8 字符边界截取。
    cn_line = "中文字符" * 10
    partial = truncate_tail(cn_line, max_lines=10, max_bytes=10)
    assert partial.truncated is True
    assert partial.truncated_by == "bytes"
    assert partial.last_line_partial is True
    assert len(partial.content.encode("utf-8")) <= 10
    assert cn_line.endswith(partial.content)


async def test_tool_output_truncation_hook_in_agent() -> None:
    async def big_exec(
        tool_call_id: str, params: dict[str, Any], on_update: Any
    ) -> AgentToolResult:
        text = "\n".join(f"row-{i}" for i in range(20))
        return AgentToolResult.of(text, details={"total": 20})

    read_tool = AgentTool(
        name="read_file", description="读文件", parameters={"type": "object"}, execute=big_exec
    )
    bash_tool = AgentTool(
        name="run_cmd", description="跑命令", parameters={"type": "object"}, execute=big_exec
    )
    hook = tool_output_truncation_hook(max_lines=3, max_bytes=1024, tail_tools={"run_cmd"})

    model = ScriptedModel(
        [
            tool_reply(call("read_file", {}), call("run_cmd", {})),
            text_reply("ok"),
        ]
    )
    agent = Agent(model=model, tools=[read_tool, bash_tool], after_tool_call=hook)
    await agent.prompt("go")

    tool_results = [m for m in agent.state.messages if m.role == "tool_result"]
    assert "row-0" in tool_results[0].content[0].text
    assert "row-19" not in tool_results[0].content[0].text
    assert tool_results[0].details == {"total": 20}
    assert "row-19" in tool_results[1].content[0].text
    assert "row-0" not in tool_results[1].content[0].text


def test_message_chars_and_context_tokens_with_valid_usage_from() -> None:
    assistant = AssistantMessage(
        content=(
            ThinkingContent("思考" * 50),
            TextContent("回答"),
            ToolCall("c1", "query", {"sql": "SELECT 1"}),
        ),
        stop_reason="tool_use",
        usage=Usage(input=100, output=50, total_tokens=150),
    )
    assert message_chars(assistant) > 100
    msgs = [UserMessage.of("hi"), assistant, UserMessage.of("a" * 40)]
    est = estimate_context_tokens(msgs)
    assert est.usage_tokens == 150
    assert est.trailing_tokens == 10
    assert est.tokens == 160

    # valid_usage_from 跳过旧 usage 时，按纯估算计算，避免压缩后误用旧 usage。
    est_ignored = estimate_context_tokens(msgs, valid_usage_from=2)
    assert est_ignored.usage_tokens == 0
    assert est_ignored.last_usage_index is None


async def test_summarize_messages_and_failure_guards() -> None:
    history: tuple[AgentMessage, ...] = (
        SystemMessage("sys"),
        UserMessage.of("任务目标：" + "甲" * 200),
        AssistantMessage(
            (ThinkingContent("不要序列化思考"), ToolCall("c1", "search", {"q": "k"})), "tool_use"
        ),
        ToolResultMessage("c1", "search", (TextContent("检索结果：" + "乙" * 200),)),
        AssistantMessage((TextContent("第一轮结论"),), "stop"),
        UserMessage.of("第二轮追问"),
        AssistantMessage((TextContent("第二轮结论"),), "stop"),
    )
    serialized = serialize_conversation(history)
    assert "不要序列化思考" not in serialized
    assert '[Assistant tool calls]: search(q="k")' in serialized

    cut = find_cut_point(history, keep_recent_tokens=20)
    assert cut > 1
    assert not isinstance(history[cut], ToolResultMessage)

    summary_model = ScriptedModel(
        [text_reply("## Goal\n完成任务", usage=Usage(input=50, output=20, total_tokens=70))]
    )
    compaction = await summarize_messages(history, model=summary_model, keep_recent_tokens=20)
    assert compaction is not None
    assert compaction.summary == "## Goal\n完成任务"
    assert compaction.usage.total_tokens == 70

    rebuilt = apply_compaction_summary(history, compaction)
    assert isinstance(rebuilt[0], SystemMessage)
    assert "<compaction_summary>" in rebuilt[1].content[0].text
    assert rebuilt[2:] == compaction.kept_messages

    # 拒绝 error、length 截断摘要及尝试调用工具的异常摘要。
    with pytest.raises(RuntimeError, match="摘要压缩失败"):
        await summarize_messages(
            history, model=ScriptedModel([error_reply("boom")]), keep_recent_tokens=20
        )
    with pytest.raises(RuntimeError, match="长度上限"):
        await summarize_messages(
            history,
            model=ScriptedModel([AssistantMessage((TextContent("半截摘要"),), "length")]),
            keep_recent_tokens=20,
        )
    with pytest.raises(RuntimeError, match="调用工具"):
        await summarize_messages(
            history,
            model=ScriptedModel([tool_reply(call("search", {"q": "x"}))]),
            keep_recent_tokens=20,
        )

    # 增量更新旧摘要与自定义重点提示。
    update_model = ScriptedModel([text_reply("增量更新后的摘要")])
    updated = await summarize_messages(
        history,
        model=update_model,
        keep_recent_tokens=20,
        previous_summary="旧摘要内容",
        custom_instructions="保留表名与口径",
    )
    assert updated is not None and updated.summary == "增量更新后的摘要"
    sent_prompt = update_model.contexts[0].messages[1].content[0].text
    assert "<previous_summary>\n旧摘要内容\n</previous_summary>" in sent_prompt
    assert "保留表名与口径" in sent_prompt

    # 摘要模型流在 break / 正常返回时必须显式关闭，触发连接器的 finally 清理。
    stream_closed = False

    class TrackingModel:
        def stream(self, ctx: ModelContext) -> Any:
            async def gen() -> Any:
                nonlocal stream_closed
                try:
                    yield StreamDone(text_reply("清理后的摘要"))
                    yield StreamDone(text_reply("unreachable"))
                finally:
                    stream_closed = True

            return gen()

    tracked = await summarize_messages(history, model=TrackingModel(), keep_recent_tokens=20)
    assert tracked is not None and tracked.summary == "清理后的摘要"
    assert stream_closed is True
