"""多钩子组合器，按 Pi / `pi-python` 处理链规则组合 `agent_looplite` 回调。

把多组循环钩子合成为 `agent_looplite` 所需的 5 个单回调：
- `before_tool_call`：按注册顺序执行，首个返回 `block=True` 立即短路；
- `after_tool_call`、`transform_context`、`convert_to_llm`：链式传递，后一个钩子看到前一个的输出；
- `finish_turn`：全部执行，最终结果中 `"end"` 优先于 `"continue"`。

连接器层的 `on_payload` 属于 `ChatCompletionsClient` 而非循环配置，通过独立的
`compose_on_payload()` 串联后直接传入连接器。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from agent_looplite import (
    UNSET,
    AfterToolCallContext,
    AfterToolCallResult,
    AgentMessage,
    AgentToolResult,
    BeforeToolCallContext,
    BeforeToolCallResult,
    TurnContext,
)

TurnDecision = Literal["continue", "end"] | None
MessagesHook = Callable[[tuple[AgentMessage, ...]], Awaitable[Sequence[AgentMessage]]]
BeforeToolCall = Callable[[BeforeToolCallContext], Awaitable[BeforeToolCallResult | None]]
AfterToolCall = Callable[[AfterToolCallContext], Awaitable[AfterToolCallResult | None]]
FinishTurn = Callable[[TurnContext], Awaitable[TurnDecision]]
OnPayload = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]]
ToolFilter = Collection[str] | Callable[[str], bool]


def _make_matcher(tool_filter: ToolFilter | None) -> Callable[[str], bool] | None:
    if tool_filter is None:
        return None
    if isinstance(tool_filter, str):
        raise TypeError("tools 过滤条件不能是单个字符串，请传入工具名集合（如 {'tool'}）或谓词函数")
    if callable(tool_filter):
        return tool_filter
    allowed = frozenset(tool_filter)
    return lambda name: name in allowed


def _filter_before(hook: BeforeToolCall, tool_filter: ToolFilter | None) -> BeforeToolCall:
    matcher = _make_matcher(tool_filter)
    if matcher is None:
        return hook

    async def wrapped(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        if not matcher(ctx.tool_call.name):
            return None
        return await hook(ctx)

    return wrapped


def _filter_after(hook: AfterToolCall, tool_filter: ToolFilter | None) -> AfterToolCall:
    matcher = _make_matcher(tool_filter)
    if matcher is None:
        return hook

    async def wrapped(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        if not matcher(ctx.tool_call.name):
            return None
        return await hook(ctx)

    return wrapped


@dataclass(frozen=True, slots=True)
class HookSet:
    """一组可复用的循环钩子。

    设置 `tools` 时，过滤本组内的 `before_tool_call` 和 `after_tool_call`；
    直接调用 `loop_kwargs()` 或经由 `HookRegistry` 组合时均生效。
    """

    transform_context: MessagesHook | None = None
    convert_to_llm: MessagesHook | None = None
    before_tool_call: BeforeToolCall | None = None
    after_tool_call: AfterToolCall | None = None
    finish_turn: FinishTurn | None = None
    tools: ToolFilter | None = None

    def loop_kwargs(self) -> dict[str, Any]:
        """返回可直接解包给 `AgentLoopConfig` 或 `Agent` 的 5 个钩子参数。"""
        before = (
            _filter_before(self.before_tool_call, self.tools)
            if self.before_tool_call is not None
            else None
        )
        after = (
            _filter_after(self.after_tool_call, self.tools)
            if self.after_tool_call is not None
            else None
        )
        return {
            "transform_context": self.transform_context,
            "convert_to_llm": self.convert_to_llm,
            "before_tool_call": before,
            "after_tool_call": after,
            "finish_turn": self.finish_turn,
        }


class HookRegistry:
    """按注册顺序收集多组循环钩子，并合成为单套 `HookSet`。"""

    def __init__(self) -> None:
        self._transform_context: list[MessagesHook] = []
        self._convert_to_llm: list[MessagesHook] = []
        self._before_tool_call: list[BeforeToolCall] = []
        self._after_tool_call: list[AfterToolCall] = []
        self._finish_turn: list[FinishTurn] = []

    def add(self, item: HookSet | HookRegistry) -> HookRegistry:
        if isinstance(item, HookRegistry):
            self._transform_context.extend(item._transform_context)
            self._convert_to_llm.extend(item._convert_to_llm)
            self._before_tool_call.extend(item._before_tool_call)
            self._after_tool_call.extend(item._after_tool_call)
            self._finish_turn.extend(item._finish_turn)
            return self
        if item.transform_context is not None:
            self._transform_context.append(item.transform_context)
        if item.convert_to_llm is not None:
            self._convert_to_llm.append(item.convert_to_llm)
        if item.before_tool_call is not None:
            self._before_tool_call.append(_filter_before(item.before_tool_call, item.tools))
        if item.after_tool_call is not None:
            self._after_tool_call.append(_filter_after(item.after_tool_call, item.tools))
        if item.finish_turn is not None:
            self._finish_turn.append(item.finish_turn)
        return self

    def on_transform_context(self, hook: MessagesHook) -> HookRegistry:
        self._transform_context.append(hook)
        return self

    def on_convert_to_llm(self, hook: MessagesHook) -> HookRegistry:
        self._convert_to_llm.append(hook)
        return self

    def on_before_tool_call(
        self, hook: BeforeToolCall, *, tools: ToolFilter | None = None
    ) -> HookRegistry:
        self._before_tool_call.append(_filter_before(hook, tools))
        return self

    def on_after_tool_call(
        self, hook: AfterToolCall, *, tools: ToolFilter | None = None
    ) -> HookRegistry:
        self._after_tool_call.append(_filter_after(hook, tools))
        return self

    def on_finish_turn(self, hook: FinishTurn) -> HookRegistry:
        self._finish_turn.append(hook)
        return self

    def build(self) -> HookSet:
        return HookSet(
            transform_context=_chain_messages(self._transform_context),
            convert_to_llm=_chain_messages(self._convert_to_llm),
            before_tool_call=_chain_before(self._before_tool_call),
            after_tool_call=_chain_after(self._after_tool_call),
            finish_turn=_chain_finish_turn(self._finish_turn),
        )


def compose_hooks(*items: HookSet | HookRegistry | None) -> HookSet:
    """按参数顺序合并多个 `HookSet` 或 `HookRegistry`，忽略 `None`。"""
    registry = HookRegistry()
    for item in items:
        if item is not None:
            registry.add(item)
    return registry.build()


def compose_on_payload(*hooks: OnPayload | None) -> OnPayload | None:
    """按顺序串联多个 `ChatCompletionsClient.on_payload` 回调；返回 `None` 沿用当前请求体。"""
    active = tuple(hook for hook in hooks if hook is not None)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    async def composed(body: dict[str, Any]) -> dict[str, Any] | None:
        current = body
        changed = False
        for hook in active:
            updated = await hook(current)
            if updated is not None:
                current = updated
                changed = True
        return current if changed else None

    return composed


def _chain_messages(hooks: Sequence[MessagesHook]) -> MessagesHook | None:
    active = tuple(hooks)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    async def composed(messages: tuple[AgentMessage, ...]) -> Sequence[AgentMessage]:
        current: tuple[AgentMessage, ...] = messages
        for hook in active:
            current = tuple(await hook(current))
        return current

    return composed


def _chain_before(hooks: Sequence[BeforeToolCall]) -> BeforeToolCall | None:
    active = tuple(hooks)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    async def composed(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        for hook in active:
            decision = await hook(ctx)
            if decision is not None and decision.block:
                return decision
        return None

    return composed


def _chain_after(hooks: Sequence[AfterToolCall]) -> AfterToolCall | None:
    active = tuple(hooks)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    async def composed(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        current_result = ctx.result
        changed = False
        for hook in active:
            step_ctx = replace(ctx, result=current_result, is_error=current_result.is_error)
            override = await hook(step_ctx)
            if override is None:
                continue
            current_result = _apply_override(current_result, override)
            changed = True
        if not changed:
            return None
        return AfterToolCallResult(
            content=current_result.content,
            details=current_result.details,
            is_error=current_result.is_error,
            terminate=current_result.terminate,
        )

    return composed


def _apply_override(result: AgentToolResult, override: AfterToolCallResult) -> AgentToolResult:
    return AgentToolResult(
        content=result.content if override.content is None else override.content,
        details=result.details if override.details is UNSET else override.details,
        is_error=result.is_error if override.is_error is None else override.is_error,
        terminate=result.terminate if override.terminate is None else override.terminate,
    )


def _chain_finish_turn(hooks: Sequence[FinishTurn]) -> FinishTurn | None:
    active = tuple(hooks)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    async def composed(ctx: TurnContext) -> TurnDecision:
        should_end = False
        should_continue = False
        for hook in active:
            decision = await hook(ctx)
            if decision == "end":
                should_end = True
            elif decision == "continue":
                should_continue = True
        if should_end:
            return "end"
        if should_continue:
            return "continue"
        return None

    return composed
