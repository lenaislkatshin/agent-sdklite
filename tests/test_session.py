from __future__ import annotations

from pathlib import Path

import pytest
from agent_looplite import (
    AssistantMessage,
    CustomMessage,
    SystemMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_looplite.testing import ScriptedModel, text_reply

from agent_sdklite import (
    InMemorySessionStore,
    JsonlSessionStore,
    SessionHeader,
    SessionManager,
)


async def test_jsonl_store_persistence_u2028_and_id_validation(tmp_path: Path) -> None:
    store = JsonlSessionStore(tmp_path)
    with pytest.raises(ValueError, match="非法的 session_id"):
        await SessionManager.open(store, "../escape")

    mgr = await SessionManager.open(store, "sess-001", metadata={"env": "test"})
    with pytest.raises(ValueError, match="会话已存在"):
        await store.create(SessionHeader(id="sess-001"))

    await mgr.append_message(SystemMessage("系统提示"))
    # 包含 U+2028 / U+2029 行分隔符的正文写入后必须可完整重载。
    await mgr.append_message(UserMessage.of("第一段\u2028第二段\u2029第三段"))
    await mgr.append_message(
        AssistantMessage(
            (ToolCall("c1", "add", {"a": 1, "b": 2}),),
            "tool_use",
            Usage(input=10, output=5, total_tokens=15),
            "test-model",
        )
    )
    await mgr.append_message(ToolResultMessage("c1", "add", (TextContent("3"),), details={"v": 3}))
    await mgr.append_custom("checkpoint", {"tag": "v1"})

    assert await store.list_ids() == ("sess-001",)

    reopened = await SessionManager.open(store, "sess-001")
    assert reopened.header.metadata == {"env": "test"}
    assert len(reopened.entries) == 5
    ctx = reopened.build_context()
    assert len(ctx) == 4
    assert isinstance(ctx[0], SystemMessage)
    assert ctx[1].content[0].text == "第一段\u2028第二段\u2029第三段"
    assert isinstance(ctx[3], ToolResultMessage) and ctx[3].details == {"v": 3}

    await store.delete("sess-001")
    assert await store.list_ids() == ()


async def test_branch_fork_compaction_validation_and_context_rebuild() -> None:
    store = InMemorySessionStore()
    mgr = await SessionManager.open(store, "main")

    e_sys = await mgr.append_message(SystemMessage("静态提示"))
    e_u1 = await mgr.append_message(UserMessage.of("问题一"))
    e_a1 = await mgr.append_message(AssistantMessage((TextContent("回答一"),), "stop"))
    e_u2 = await mgr.append_message(UserMessage.of("问题二"))
    await mgr.append_message(AssistantMessage((TextContent("回答二"),), "stop"))

    # 从 e_a1 分叉出另一条支线。
    mgr.branch(e_a1.id)
    e_alt = await mgr.append_message(UserMessage.of("支线问题"))
    alt_ctx = mgr.build_context()
    assert [m.role for m in alt_ctx] == ["system", "user", "assistant", "user"]
    assert alt_ctx[-1].content[0].text == "支线问题"

    # 切回 e_u2 所在分支：引用另一分支的节点做压缩快照必须被拒绝。
    mgr.branch(e_u2.id)
    await mgr.append_message(AssistantMessage((ToolCall("c1", "lookup", {"k": "v"}),), "tool_use"))
    e_tr = await mgr.append_message(ToolResultMessage("c1", "lookup", (TextContent("结果"),)))
    e_a2 = await mgr.append_message(AssistantMessage((TextContent("回答二新"),), "stop"))
    with pytest.raises(KeyError, match="不在当前分支"):
        await mgr.append_compaction("跨分支", first_kept_entry_id=e_alt.id, tokens_before=100)
    # 禁止把 ToolResultMessage 设为首条保留记录，防止拆开工具调用与结果。
    with pytest.raises(ValueError, match="ToolResultMessage"):
        await mgr.append_compaction("拆开工具对", first_kept_entry_id=e_tr.id, tokens_before=100)

    await mgr.append_compaction("第一轮已完成摘要", first_kept_entry_id=e_u2.id, tokens_before=500)
    e_u3 = await mgr.append_message(UserMessage.of("问题三"))

    rebuilt = mgr.build_context()
    assert isinstance(rebuilt[0], SystemMessage) and rebuilt[0].content == "静态提示"
    assert "<compaction_summary>" in rebuilt[1].content[0].text
    assert "第一轮已完成摘要" in rebuilt[1].content[0].text
    assert [m.role for m in rebuilt[2:]] == [
        "user",
        "assistant",
        "tool_result",
        "assistant",
        "user",
    ]
    assert rebuilt[-1].content[0].text == "问题三"

    # fork 到新会话，验证上下文一致且记录了 parent_session。
    forked = await mgr.fork("fork-1")
    assert forked.header.parent_session == "main"
    assert forked.build_context() == rebuilt

    assert mgr.get_entry(e_sys.id) is not None
    assert mgr.get_entry(e_u1.id) is not None
    assert mgr.get_entry(e_alt.id) is not None
    assert mgr.get_entry(e_a2.id) is not None
    assert mgr.get_entry(e_u3.id) is not None

    # 回到空根并开出完全独立的新分支，验证外传 system_prompt 正确前置。
    mgr.branch(None)
    await mgr.append_message(UserMessage.of("新根问题"))
    fresh_ctx = mgr.build_context(system_prompt="新系统提示")
    assert [m.role for m in fresh_ctx] == ["system", "user"]
    assert fresh_ctx[0].content == "新系统提示"
    assert fresh_ctx[1].content[0].text == "新根问题"


async def test_session_compact_and_post_compaction_token_estimate() -> None:
    store = InMemorySessionStore()
    mgr = await SessionManager.open(store, "long-sess")

    await mgr.append_message(SystemMessage("sys"))
    await mgr.append_message(UserMessage.of("第一轮：" + "甲" * 200))
    await mgr.append_message(
        AssistantMessage(
            (TextContent("第一轮结论：" + "乙" * 200),),
            "stop",
            usage=Usage(input=5000, output=1000, total_tokens=6000),
        )
    )
    await mgr.append_message(UserMessage.of("第二轮问题"))
    await mgr.append_message(
        AssistantMessage(
            (TextContent("第二轮简短答复"),),
            "stop",
            usage=Usage(input=9000, output=1000, total_tokens=10000),
        )
    )

    # 压缩前应信任最后一条助手的真实 usage（10000）。
    assert mgr.estimate_context_tokens().tokens == 10000

    sum_model = ScriptedModel(
        [
            text_reply("第一版摘要", usage=Usage(input=80, output=20, total_tokens=100)),
            text_reply("第二版增量摘要", usage=Usage(input=90, output=25, total_tokens=115)),
        ]
    )
    entry1 = await mgr.compact(model=sum_model, keep_recent_tokens=5)
    assert entry1 is not None
    assert entry1.summary == "第一版摘要"
    assert entry1.tokens_before == 10000

    # 压缩后立即可见：不再误用压缩前的 10000 usage，而是按投影消息重新估算。
    after_est = mgr.estimate_context_tokens()
    assert after_est.usage_tokens == 0
    assert after_est.tokens < 500
    # 叶节点已是压缩记录时再次 compact 返回 None。
    assert await mgr.compact(model=sum_model, keep_recent_tokens=5) is None

    # 追加压缩后的新轮次：新回复的 usage 应被信任，且二次压缩带入 previous_summary。
    await mgr.append_message(UserMessage.of("第三轮：" + "丙" * 100))
    await mgr.append_message(
        AssistantMessage(
            (TextContent("第三轮答复"),),
            "stop",
            usage=Usage(input=400, output=50, total_tokens=450),
        )
    )
    assert mgr.estimate_context_tokens().tokens == 450

    entry2 = await mgr.compact(model=sum_model, keep_recent_tokens=5)
    assert entry2 is not None and entry2.summary == "第二版增量摘要"
    second_prompt = sum_model.contexts[1].messages[1].content[0].text
    assert "<previous_summary>\n第一版摘要\n</previous_summary>" in second_prompt


async def test_compaction_with_custom_message_between_tool_call_and_result() -> None:
    store = InMemorySessionStore()
    mgr = await SessionManager.open(store, "custom-between")

    await mgr.append_message(UserMessage.of("历史问题：" + "甲" * 200))
    await mgr.append_message(AssistantMessage((TextContent("历史答复：" + "乙" * 200),), "stop"))
    e_call = await mgr.append_message(
        AssistantMessage((ToolCall("c1", "lookup", {"k": "v"}),), "tool_use")
    )
    e_card = await mgr.append_message(CustomMessage("ui_card", {"status": "running"}))
    await mgr.append_message(ToolResultMessage("c1", "lookup", (TextContent("工具结果"),)))

    # 手工把夹在调用与结果之间的 CustomMessage 设为保留起点，必须拒绝。
    with pytest.raises(ValueError, match="ToolResultMessage"):
        await mgr.append_compaction("拆开", first_kept_entry_id=e_card.id, tokens_before=100)

    # 自动压缩必须把调用、中间卡片与结果视作同一原子块，不触发落盘报错。
    entry = await mgr.compact(
        model=ScriptedModel([text_reply("自动摘要")]),
        keep_recent_tokens=5,
    )
    assert entry is not None
    assert entry.first_kept_entry_id == e_call.id
    ctx = mgr.build_context()
    standard_roles = [m.role for m in ctx if not isinstance(m, CustomMessage)]
    assert standard_roles == ["user", "assistant", "tool_result"]
