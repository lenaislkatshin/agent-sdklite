"""工具大输出截断与上下文摘要压缩，对齐 Pi `tools/truncate.ts` 与 `compaction/`。

提供两层可独立选用的能力：
1. 工具大输出截断：`truncate_head` / `truncate_tail` 按行数与 UTF-8 字节双阈值截断，不截半行，
   并可通过 `tool_output_truncation_hook` 挂接为 `after_tool_call` 钩子；
2. Token 估算与显式 LLM 摘要压缩：`estimate_tokens`、`estimate_context_tokens`、`find_cut_point`、
   `summarize_messages` 与 `apply_compaction_summary`，建议在回合间隙显式调用或经由
   `SessionManager.compact()` 落盘。
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from agent_looplite import (
    AfterToolCallContext,
    AfterToolCallResult,
    AgentMessage,
    AssistantMessage,
    CustomMessage,
    ModelClient,
    ModelContext,
    StreamDone,
    StreamError,
    SystemMessage,
    TextContent,
    ThinkingContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)

AfterToolCall = Callable[[AfterToolCallContext], Awaitable[AfterToolCallResult | None]]

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
DEFAULT_TOOL_SUMMARY_CHARS = 2000

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context summarization assistant. Read the conversation history and produce a "
    "concise, structured summary preserving goals, decisions, verified facts, tool findings, "
    "and pending tasks.\n\n"
    "Do NOT continue the conversation. Do NOT answer user questions. Output ONLY the summary."
)

DEFAULT_SUMMARY_PROMPT = (
    "Summarize the conversation above into the following sections:\n"
    "## Goal\n## Progress & Verified Findings\n## Decisions & Constraints\n## Next Steps"
)

UPDATE_SUMMARY_PROMPT = (
    "Update the previous summary using the new conversation segment below. Preserve still-valid "
    "facts and update progress and next steps."
)


# ---------------------------------------------------------------------------
# 1. 工具大输出截断（对齐 Pi `tools/truncate.ts`）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TruncationResult:
    content: str
    truncated: bool
    truncated_by: Literal["lines", "bytes"] | None
    total_lines: int
    total_bytes: int
    output_lines: int
    output_bytes: int
    last_line_partial: bool
    first_line_exceeds_limit: bool
    max_lines: int
    max_bytes: int


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes}B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f}KB"
    return f"{num_bytes / (1024 * 1024):.1f}MB"


def _split_lines(content: str) -> list[str]:
    if not content:
        return []
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    return lines


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _truncate_bytes_from_end(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 0:
        return ""
    start = len(encoded) - max_bytes
    # 向后跳过 UTF-8 续字节（10xxxxxx），对齐到合法字符边界。
    while start < len(encoded) and (encoded[start] & 0xC0) == 0x80:
        start += 1
    return encoded[start:].decode("utf-8")


def truncate_head(
    content: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> TruncationResult:
    """保留开头若干完整行，先达到行数或 UTF-8 字节上限即停止。"""
    total_bytes = _utf8_len(content)
    lines = _split_lines(content)
    total_lines = len(lines)

    if total_lines <= max_lines and total_bytes <= max_bytes:
        return TruncationResult(
            content=content,
            truncated=False,
            truncated_by=None,
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=total_lines,
            output_bytes=total_bytes,
            last_line_partial=False,
            first_line_exceeds_limit=False,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    if max_lines > 0 and lines and _utf8_len(lines[0]) > max_bytes:
        return TruncationResult(
            content="",
            truncated=True,
            truncated_by="bytes",
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=0,
            output_bytes=0,
            last_line_partial=False,
            first_line_exceeds_limit=True,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    kept: list[str] = []
    kept_bytes = 0
    # 若循环遍历完所有行未触发行上限（例如仅末尾换行使总字节超限），归因于字节上限。
    truncated_by: Literal["lines", "bytes"] = "bytes"
    for index, line in enumerate(lines):
        if index >= max_lines:
            truncated_by = "lines"
            break
        line_bytes = _utf8_len(line) + (1 if index > 0 else 0)
        if kept_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            break
        kept.append(line)
        kept_bytes += line_bytes

    output = "\n".join(kept)
    return TruncationResult(
        content=output,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(kept),
        output_bytes=_utf8_len(output),
        last_line_partial=False,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


def truncate_tail(
    content: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> TruncationResult:
    """保留末尾若干完整行；若最后一行单独超过字节上限，则按 UTF-8 边界截取该行末尾。"""
    total_bytes = _utf8_len(content)
    lines = _split_lines(content)
    total_lines = len(lines)

    if total_lines <= max_lines and total_bytes <= max_bytes:
        return TruncationResult(
            content=content,
            truncated=False,
            truncated_by=None,
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=total_lines,
            output_bytes=total_bytes,
            last_line_partial=False,
            first_line_exceeds_limit=False,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    kept: list[str] = []
    kept_bytes = 0
    truncated_by: Literal["lines", "bytes"] = "bytes"
    last_line_partial = False

    for line in reversed(lines):
        if len(kept) >= max_lines:
            truncated_by = "lines"
            break
        line_bytes = _utf8_len(line) + (1 if kept else 0)
        if kept_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            if not kept:
                partial = _truncate_bytes_from_end(line, max_bytes)
                kept.append(partial)
                kept_bytes = _utf8_len(partial)
                last_line_partial = True
            break
        kept.append(line)
        kept_bytes += line_bytes

    kept.reverse()
    output = "\n".join(kept)
    return TruncationResult(
        content=output,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(kept),
        output_bytes=_utf8_len(output),
        last_line_partial=last_line_partial,
        first_line_exceeds_limit=False,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


def tool_output_truncation_hook(
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    mode: Literal["head", "tail"] = "head",
    tail_tools: Collection[str] = (),
    notice_formatter: Callable[[TruncationResult, Literal["head", "tail"]], str] | None = None,
) -> AfterToolCall:
    """生成 `after_tool_call` 钩子，在超大工具输出进入历史前自动截断。"""
    tail_set = frozenset(tail_tools)

    async def hook(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        raw = "\n".join(block.text for block in ctx.result.content)
        chosen: Literal["head", "tail"] = "tail" if ctx.tool_call.name in tail_set else mode
        result = (
            truncate_tail(raw, max_lines=max_lines, max_bytes=max_bytes)
            if chosen == "tail"
            else truncate_head(raw, max_lines=max_lines, max_bytes=max_bytes)
        )
        if not result.truncated:
            return None
        if notice_formatter is not None:
            note = notice_formatter(result, chosen)
        else:
            direction = "末尾" if chosen == "tail" else "开头"
            note = (
                f"[工具输出已截断：保留{direction} {result.output_lines}/{result.total_lines} 行，"
                f"{format_size(result.output_bytes)}/{format_size(result.total_bytes)}]"
            )
        combined = f"{result.content}\n\n{note}" if result.content else note
        return AfterToolCallResult(content=(TextContent(combined),))

    return hook


# ---------------------------------------------------------------------------
# 2. 消息体量与 Token 估算（对齐 Pi `compaction.ts`）
# ---------------------------------------------------------------------------


def message_chars(message: AgentMessage) -> int:
    """计算一条消息的真实字符体量，包含思考内容和工具调用参数。"""
    if isinstance(message, SystemMessage):
        return len(message.content)
    if isinstance(message, UserMessage):
        return sum(len(block.text) for block in message.content)
    if isinstance(message, ToolResultMessage):
        return sum(len(block.text) for block in message.content)
    if isinstance(message, AssistantMessage):
        total = 0
        for block in message.content:
            if isinstance(block, TextContent):
                total += len(block.text)
            elif isinstance(block, ThinkingContent):
                total += len(block.thinking)
            else:
                total += len(block.name) + len(
                    json.dumps(block.arguments, ensure_ascii=False, separators=(",", ":"))
                )
        return total
    return 0


def estimate_tokens(message: AgentMessage) -> int:
    """保守估算单条消息的 token 数（`ceil(chars / 4)`），对齐 Pi。"""
    chars = message_chars(message)
    return (chars + 3) // 4


@dataclass(frozen=True, slots=True)
class ContextUsageEstimate:
    tokens: int
    usage_tokens: int
    trailing_tokens: int
    last_usage_index: int | None


def estimate_context_tokens(
    messages: Sequence[AgentMessage],
    *,
    valid_usage_from: int = 0,
) -> ContextUsageEstimate:
    """估算当前上下文总 token：优先取有效范围内的最后一条助手回复 `usage`，再加其后估算。

    `valid_usage_from` 指定可信任 `usage` 的起始下标（例如会话压缩之后的新增区间起点），
    避免把压缩前保留下来的旧助手 `usage` 当成压缩后的上下文规模。
    """
    start = max(0, valid_usage_from)
    last_index: int | None = None
    usage_tokens = 0
    for index in range(len(messages) - 1, start - 1, -1):
        msg = messages[index]
        if isinstance(msg, AssistantMessage) and msg.stop_reason not in ("error", "aborted"):
            u = msg.usage
            computed = u.total_tokens or (u.input + u.output + u.cache_read + u.cache_write)
            if computed > 0:
                last_index = index
                usage_tokens = computed
                break

    if last_index is None:
        estimated = sum(estimate_tokens(m) for m in messages)
        return ContextUsageEstimate(estimated, 0, estimated, None)

    trailing = sum(estimate_tokens(m) for m in messages[last_index + 1 :])
    return ContextUsageEstimate(usage_tokens + trailing, usage_tokens, trailing, last_index)


# ---------------------------------------------------------------------------
# 3. 显式 LLM 摘要压缩（对齐 Pi `compaction.ts` / `utils.ts`）
# ---------------------------------------------------------------------------


def _protected_head(messages: Sequence[AgentMessage]) -> int:
    head = 0
    while head < len(messages) and isinstance(messages[head], SystemMessage):
        head += 1
    return head


def _atomic_blocks(messages: Sequence[AgentMessage], start: int, end: int) -> list[tuple[int, int]]:
    """把 `[start, end)` 切成不可拆分的原子块：`AssistantMessage(tool_calls)` + 后续工具结果。"""
    blocks: list[tuple[int, int]] = []
    index = start
    while index < end:
        block_end = index + 1
        msg = messages[index]
        if isinstance(msg, AssistantMessage) and msg.tool_calls:
            scan = block_end
            while scan < end and isinstance(messages[scan], (ToolResultMessage, CustomMessage)):
                if isinstance(messages[scan], ToolResultMessage):
                    block_end = scan + 1
                scan += 1
        blocks.append((index, block_end))
        index = block_end
    return blocks


def serialize_conversation(
    messages: Sequence[AgentMessage],
    *,
    tool_result_max_chars: int = DEFAULT_TOOL_SUMMARY_CHARS,
) -> str:
    """把对话历史序列化为纯文本，防止摘要模型把历史当成待续写对话。省略思考内容，对齐 Pi。"""
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, (SystemMessage, CustomMessage)):
            continue
        if isinstance(msg, UserMessage):
            text = "".join(b.text for b in msg.content).strip()
            if text:
                parts.append(f"[User]: {text}")
        elif isinstance(msg, AssistantMessage):
            if msg.text.strip():
                parts.append(f"[Assistant]: {msg.text}")
            if msg.tool_calls:
                rendered_calls: list[str] = []
                for tc in msg.tool_calls:
                    args = ", ".join(
                        f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in tc.arguments.items()
                    )
                    rendered_calls.append(f"{tc.name}({args})")
                parts.append(f"[Assistant tool calls]: {'; '.join(rendered_calls)}")
        elif isinstance(msg, ToolResultMessage):
            text = "\n".join(b.text for b in msg.content).strip()
            if text:
                if len(text) > tool_result_max_chars:
                    omitted = len(text) - tool_result_max_chars
                    text = (
                        f"{text[:tool_result_max_chars]}\n\n"
                        f"[... {omitted} more characters truncated]"
                    )
                label = f"{msg.tool_name}, error" if msg.is_error else msg.tool_name
                parts.append(f"[Tool result ({label})]: {text}")
    return "\n\n".join(parts)


def find_cut_point(messages: Sequence[AgentMessage], *, keep_recent_tokens: int = 20000) -> int:
    """从末尾倒数累计 token，返回首个保留消息下标；保证切分点不落在孤儿 `ToolResultMessage` 上。"""
    head = _protected_head(messages)
    blocks = _atomic_blocks(messages, head, len(messages))
    if len(blocks) <= 1:
        return head

    accumulated = 0
    cut_index = head
    for b_start, b_end in reversed(blocks):
        block_tokens = sum(estimate_tokens(messages[i]) for i in range(b_start, b_end))
        accumulated += block_tokens
        cut_index = b_start
        if accumulated >= keep_recent_tokens:
            break
    return cut_index


@dataclass(frozen=True, slots=True)
class CompactionSummary:
    summary: str
    first_kept_index: int
    kept_messages: tuple[AgentMessage, ...]
    dropped_messages: tuple[AgentMessage, ...]
    tokens_before: int
    usage: Usage


async def summarize_messages(
    messages: Sequence[AgentMessage],
    *,
    model: ModelClient,
    keep_recent_tokens: int = 20000,
    previous_summary: str | None = None,
    custom_instructions: str | None = None,
    tool_result_max_chars: int = DEFAULT_TOOL_SUMMARY_CHARS,
) -> CompactionSummary | None:
    """把切分点之前的早期消息交由模型总结为结构化摘要。无可压缩消息时返回 `None`。"""
    head = _protected_head(messages)
    cut = find_cut_point(messages, keep_recent_tokens=keep_recent_tokens)
    if cut <= head:
        return None

    dropped = tuple(messages[head:cut])
    kept = tuple(messages[cut:])
    conversation = serialize_conversation(dropped, tool_result_max_chars=tool_result_max_chars)
    if not conversation:
        return None

    tokens_before = estimate_context_tokens(messages).tokens
    prompt_parts: list[str] = []
    if previous_summary:
        prompt_parts.append(f"<previous_summary>\n{previous_summary.strip()}\n</previous_summary>")
        prompt_parts.append(UPDATE_SUMMARY_PROMPT)
    else:
        prompt_parts.append(DEFAULT_SUMMARY_PROMPT)
    if custom_instructions:
        prompt_parts.append(f"Additional focus:\n{custom_instructions.strip()}")
    prompt_parts.append(f"<conversation>\n{conversation}\n</conversation>")

    request = ModelContext(
        messages=(
            SystemMessage(SUMMARIZATION_SYSTEM_PROMPT),
            UserMessage.of("\n\n".join(prompt_parts)),
        ),
        tools=(),
    )

    final_message: AssistantMessage | None = None
    stream = model.stream(request)
    try:
        async for event in stream:
            if isinstance(event, StreamDone):
                final_message = event.message
                break
            if isinstance(event, StreamError):
                raise RuntimeError(f"摘要压缩失败：{event.message.error_message or '模型请求出错'}")
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            with contextlib.suppress(Exception):
                await close()

    if final_message is None:
        raise RuntimeError("摘要压缩失败：模型未返回最终消息")
    if final_message.stop_reason == "length":
        raise RuntimeError("摘要压缩失败：生成达到长度上限，摘要不完整")
    if final_message.tool_calls:
        raise RuntimeError("摘要压缩失败：摘要模型尝试调用工具")
    if not final_message.text.strip():
        raise RuntimeError("摘要压缩失败：模型未返回有效摘要内容")

    return CompactionSummary(
        summary=final_message.text.strip(),
        first_kept_index=cut,
        kept_messages=kept,
        dropped_messages=dropped,
        tokens_before=tokens_before,
        usage=final_message.usage,
    )


def apply_compaction_summary(
    messages: Sequence[AgentMessage],
    compaction: CompactionSummary,
    *,
    summary_header: str = "以下是更早对话的上下文摘要，请基于此继续完成当前任务：",
) -> tuple[AgentMessage, ...]:
    """用摘要替换已压缩段落，保留开头系统消息与尾部未压缩轮次。"""
    head = _protected_head(messages)
    summary_message = UserMessage.of(
        f"{summary_header}\n\n<compaction_summary>\n{compaction.summary}\n</compaction_summary>"
    )
    return (*messages[:head], summary_message, *compaction.kept_messages)
