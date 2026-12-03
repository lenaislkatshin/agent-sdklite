"""子 agent 工具包装与 `AgentSDK` 薄装配器。

- `subagent_tool`：把独立 `agent_loop` 封装为父 agent 可调用的 `AgentTool` 并透传进度与取消；
- `AgentSDK`：把 `skills`、`prompts`、`hooks`、`tools` 装配成标准 `Agent` 或 `AgentLoopConfig`。
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

from agent_looplite import (
    Agent,
    AgentContext,
    AgentLoopConfig,
    AgentMessage,
    AgentTool,
    AgentToolResult,
    AssistantMessage,
    ModelClient,
    RunLimits,
    SystemMessage,
    TextContent,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolUpdate,
    UserMessage,
    agent_loop,
)

from .hooks import HookRegistry, HookSet, compose_hooks
from .prompts import PromptTemplate, build_system_prompt, expand_prompt_template
from .skills import (
    DEFAULT_MAX_SKILL_FILE_BYTES,
    Skill,
    build_load_skill_tool,
    expand_skill_command,
    format_skills_for_prompt,
)

DEFAULT_SUBAGENT_LIMITS = RunLimits(
    max_model_requests=15,
    max_tool_calls=60,
    max_concurrency=4,
    tool_timeout=60.0,
    run_timeout=300.0,
)
_NORMAL_END_REASONS = frozenset({"completed", "terminated", "finish_turn"})


def subagent_tool(
    *,
    name: str,
    description: str,
    model: ModelClient,
    system_prompt: str = "",
    tools: Sequence[AgentTool] = (),
    hooks: HookSet | HookRegistry | None = None,
    limits: RunLimits = DEFAULT_SUBAGENT_LIMITS,
    tool_execution: Literal["parallel", "sequential"] = "parallel",
    label: str | None = None,
) -> AgentTool:
    """把独立上下文的 `agent_loop` 封装成父 agent 可调用的 `AgentTool`。

    父任务取消时会同步取消子循环并等待子循环收尾，保证取消信号向下透传。
    """
    composed = compose_hooks(hooks) if hooks is not None else HookSet()
    sub_tools = tuple(tools)
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "委派给子 agent 完成的具体任务说明。",
            },
            "context": {
                "type": "string",
                "description": "可选。完成该任务所需的补充背景信息。",
            },
        },
        "required": ["task"],
        "additionalProperties": False,
    }

    async def execute(
        tool_call_id: str, params: dict[str, Any], on_update: ToolUpdate
    ) -> AgentToolResult:
        task_text = str(params["task"]).strip()
        extra_context = str(params.get("context") or "").strip()
        prompt = f"{task_text}\n\n补充背景：\n{extra_context}" if extra_context else task_text

        initial_messages: list[AgentMessage] = []
        if system_prompt.strip():
            initial_messages.append(SystemMessage(system_prompt.strip()))

        config = AgentLoopConfig(
            model=model,
            tool_execution=tool_execution,
            limits=limits,
            **composed.loop_kwargs(),
        )
        stream = agent_loop(
            [UserMessage.of(prompt)],
            AgentContext(initial_messages, sub_tools),
            config,
        )
        try:
            async for event in stream:
                if isinstance(event, ToolExecutionStart):
                    await on_update(
                        {
                            "subagent": name,
                            "event": "tool_start",
                            "tool_name": event.tool_name,
                        }
                    )
                elif isinstance(event, ToolExecutionEnd):
                    await on_update(
                        {
                            "subagent": name,
                            "event": "tool_end",
                            "tool_name": event.tool_name,
                            "is_error": event.is_error,
                        }
                    )
            result = await stream.result()
        except asyncio.CancelledError:
            stream.cancel()
            with contextlib.suppress(Exception):
                await stream.result()
            raise

        replies = [m for m in result.messages if isinstance(m, AssistantMessage)]
        last_reply = replies[-1] if replies else None
        final_text = (
            last_reply.text.strip()
            if last_reply is not None and last_reply.stop_reason not in ("error", "aborted")
            else ""
        )
        details = {
            "subagent": name,
            "reason": result.reason,
            "usage": asdict(result.usage),
            "messages_count": len(result.messages),
        }

        if result.reason == "error":
            errors = [m.error_message for m in replies if m.error_message]
            err_msg = errors[-1] if errors else "subagent run failed"
            return AgentToolResult(
                content=(TextContent(f"Subagent {name} failed: {err_msg}"),),
                details=details,
                is_error=True,
            )
        incomplete_reason: str | None = None
        if result.reason not in _NORMAL_END_REASONS:
            incomplete_reason = result.reason
        elif last_reply is not None and last_reply.stop_reason == "length":
            incomplete_reason = "length"
        if incomplete_reason is not None:
            msg = f"Subagent {name} stopped before completion ({incomplete_reason})"
            if final_text:
                msg = f"{msg}\n\nPartial output:\n{final_text}"
            return AgentToolResult(
                content=(TextContent(msg),),
                details=details,
                is_error=True,
            )
        if not final_text:
            return AgentToolResult(
                content=(
                    TextContent(f"Subagent {name} finished without output ({result.reason})"),
                ),
                details=details,
                is_error=False,
            )
        return AgentToolResult.of(final_text, details=details)

    return AgentTool(
        name=name,
        description=description,
        parameters=parameters,
        execute=execute,
        label=label or name,
    )


class AgentSDK:
    """按需组合 skills、prompts、hooks 与 tools，输出标准的 `Agent` 或 `AgentLoopConfig`。

    不修改传入的 `model` 实例，也不接管宿主应用的路由或存储。
    """

    def __init__(
        self,
        *,
        model: ModelClient,
        system_prompt: str = "",
        static_sections: Sequence[str] = (),
        dynamic_sections: Sequence[str] = (),
        tools: Sequence[AgentTool] = (),
        skills: Sequence[Skill] = (),
        skill_tool_name: str = "load_skill",
        skill_allow_resources: bool = True,
        skill_include_location: bool = False,
        skill_max_bytes: int = DEFAULT_MAX_SKILL_FILE_BYTES,
        templates: Sequence[PromptTemplate] = (),
        hooks: HookSet | HookRegistry | Sequence[HookSet | HookRegistry] | None = None,
        tool_execution: Literal["parallel", "sequential"] = "parallel",
        limits: RunLimits = RunLimits(),
    ) -> None:
        self.model = model
        self.system_prompt = system_prompt
        self.static_sections = tuple(static_sections)
        self.dynamic_sections = tuple(dynamic_sections)
        self.tools = tuple(tools)
        self.skills = tuple(skills)
        self.skill_tool_name = skill_tool_name
        self.skill_allow_resources = skill_allow_resources
        self.skill_include_location = skill_include_location
        self.skill_max_bytes = skill_max_bytes
        self.templates = tuple(templates)
        self.tool_execution = tool_execution
        self.limits = limits

        if hooks is None:
            self._hooks: tuple[HookSet | HookRegistry, ...] = ()
        elif isinstance(hooks, (HookSet, HookRegistry)):
            self._hooks = (hooks,)
        else:
            self._hooks = tuple(hooks)

    def composed_hooks(self, *extra_hooks: HookSet | HookRegistry | None) -> HookSet:
        """按顺序合成全部钩子（`sdk` 内置顺序在前，`extra_hooks` 在后）。"""
        return compose_hooks(*self._hooks, *extra_hooks)

    def effective_system_prompt(self, *, dynamic_sections: Sequence[str] = ()) -> str:
        """按前缀缓存友好顺序拼装系统提示：静态规则 → skills 目录 → 动态尾部。"""
        statics: list[str] = []
        if self.system_prompt.strip():
            statics.append(self.system_prompt)
        statics.extend(self.static_sections)

        skills_text = (
            format_skills_for_prompt(
                self.skills,
                tool_name=self.skill_tool_name,
                include_location=self.skill_include_location,
            )
            if self.skills
            else ""
        )

        return build_system_prompt(
            static_sections=statics,
            skills_section=skills_text,
            dynamic_sections=(*self.dynamic_sections, *dynamic_sections),
        )

    def effective_tools(self, *, extra_tools: Sequence[AgentTool] = ()) -> tuple[AgentTool, ...]:
        """返回最终工具列表；存在模型可见 skill 且未覆盖同名工具时自动附上 `load_skill`。"""
        assembled = [*self.tools, *extra_tools]
        has_visible_skills = any(not s.disable_model_invocation for s in self.skills)
        if has_visible_skills and all(t.name != self.skill_tool_name for t in assembled):
            assembled.append(
                build_load_skill_tool(
                    self.skills,
                    name=self.skill_tool_name,
                    allow_resources=self.skill_allow_resources,
                    max_bytes=self.skill_max_bytes,
                )
            )
        return tuple(assembled)

    def expand_input(self, text: str) -> str:
        """依次展开 `/skill:<name>` 和 `/<template>` 命令，未匹配时原样返回。"""
        expanded = (
            expand_skill_command(text, self.skills, include_location=self.skill_include_location)
            if self.skills
            else text
        )
        if expanded != text:
            return expanded
        if self.templates:
            return expand_prompt_template(text, self.templates)
        return text

    def build_config(
        self,
        *,
        extra_hooks: Sequence[HookSet | HookRegistry] = (),
        limits: RunLimits | None = None,
    ) -> AgentLoopConfig:
        composed = self.composed_hooks(*extra_hooks)
        return AgentLoopConfig(
            model=self.model,
            tool_execution=self.tool_execution,
            limits=self.limits if limits is None else limits,
            **composed.loop_kwargs(),
        )

    def build_context(
        self,
        messages: Sequence[AgentMessage] = (),
        *,
        dynamic_sections: Sequence[str] = (),
        extra_tools: Sequence[AgentTool] = (),
    ) -> AgentContext:
        history = list(messages)
        prompt = self.effective_system_prompt(dynamic_sections=dynamic_sections)
        if prompt and not (history and isinstance(history[0], SystemMessage)):
            history.insert(0, SystemMessage(prompt))
        return AgentContext(history, self.effective_tools(extra_tools=extra_tools))

    def create_agent(
        self,
        messages: Sequence[AgentMessage] = (),
        *,
        dynamic_sections: Sequence[str] = (),
        extra_tools: Sequence[AgentTool] = (),
        extra_hooks: Sequence[HookSet | HookRegistry] = (),
        limits: RunLimits | None = None,
    ) -> Agent:
        composed = self.composed_hooks(*extra_hooks)
        return Agent(
            model=self.model,
            system_prompt=self.effective_system_prompt(dynamic_sections=dynamic_sections),
            tools=self.effective_tools(extra_tools=extra_tools),
            messages=messages,
            tool_execution=self.tool_execution,
            limits=self.limits if limits is None else limits,
            **composed.loop_kwargs(),
        )
