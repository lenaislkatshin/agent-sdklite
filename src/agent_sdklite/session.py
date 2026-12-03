"""轻量树状会话存储，参考 Pi `session-manager.ts` 的核心数据结构与上下文重建语义。

核心抽象是异步 `SessionStore` 协议，内置零依赖的 `InMemorySessionStore` 与 `JsonlSessionStore`
（消息编解码直接复用 `agent_looplite.encode_messages` / `decode_messages`）。需要 PostgreSQL、
Redis 等数据库时，业务项目实现 `SessionStore` 即可复用 `SessionManager` 的分支、压缩与上下文重建。
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

from agent_looplite import (
    AgentMessage,
    CustomMessage,
    ModelClient,
    SystemMessage,
    ToolResultMessage,
    UserMessage,
    decode_messages,
    encode_messages,
)

from .compact import (
    DEFAULT_TOOL_SUMMARY_CHARS,
    ContextUsageEstimate,
    estimate_context_tokens,
    summarize_messages,
)

SESSION_VERSION = 1
_SAFE_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _new_entry_id() -> str:
    return uuid.uuid4().hex[:16]


@dataclass(frozen=True, slots=True)
class SessionHeader:
    type: ClassVar[str] = "session"
    id: str
    timestamp: int = field(default_factory=_now_ms)
    version: int = SESSION_VERSION
    parent_session: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MessageEntry:
    type: ClassVar[str] = "message"
    id: str
    parent_id: str | None
    message: AgentMessage
    timestamp: int = field(default_factory=_now_ms)


@dataclass(frozen=True, slots=True)
class CompactionEntry:
    type: ClassVar[str] = "compaction"
    id: str
    parent_id: str | None
    summary: str
    first_kept_entry_id: str
    tokens_before: int
    details: Any = None
    timestamp: int = field(default_factory=_now_ms)


@dataclass(frozen=True, slots=True)
class CustomEntry:
    type: ClassVar[str] = "custom"
    id: str
    parent_id: str | None
    custom_type: str
    data: Any = None
    timestamp: int = field(default_factory=_now_ms)


SessionEntry = MessageEntry | CompactionEntry | CustomEntry


@dataclass(frozen=True, slots=True)
class SessionData:
    header: SessionHeader
    entries: tuple[SessionEntry, ...]


def encode_header(header: SessionHeader) -> dict[str, Any]:
    return {
        "type": header.type,
        "version": header.version,
        "id": header.id,
        "timestamp": header.timestamp,
        "parent_session": header.parent_session,
        "metadata": header.metadata,
    }


def decode_header(data: dict[str, Any]) -> SessionHeader:
    if data.get("type") != "session":
        raise ValueError(f"不是会话头记录：{data.get('type')!r}")
    version = data.get("version", SESSION_VERSION)
    if version != SESSION_VERSION:
        raise ValueError(f"不支持的会话格式版本：{version}")
    return SessionHeader(
        id=str(data["id"]),
        timestamp=int(data["timestamp"]),
        version=int(version),
        parent_session=data.get("parent_session"),
        metadata=dict(data.get("metadata") or {}),
    )


def encode_entry(entry: SessionEntry) -> dict[str, Any]:
    base: dict[str, Any] = {
        "type": entry.type,
        "id": entry.id,
        "parent_id": entry.parent_id,
        "timestamp": entry.timestamp,
    }
    if isinstance(entry, MessageEntry):
        base["message"] = encode_messages([entry.message])[0]
    elif isinstance(entry, CompactionEntry):
        base["summary"] = entry.summary
        base["first_kept_entry_id"] = entry.first_kept_entry_id
        base["tokens_before"] = entry.tokens_before
        base["details"] = entry.details
    else:
        base["custom_type"] = entry.custom_type
        base["data"] = entry.data
    return base


def decode_entry(data: dict[str, Any]) -> SessionEntry:
    kind = data.get("type")
    entry_id = str(data["id"])
    parent_id = data.get("parent_id")
    timestamp = int(data["timestamp"])
    if kind == "message":
        message = decode_messages([data["message"]])[0]
        return MessageEntry(entry_id, parent_id, message, timestamp)
    if kind == "compaction":
        return CompactionEntry(
            id=entry_id,
            parent_id=parent_id,
            summary=str(data["summary"]),
            first_kept_entry_id=str(data["first_kept_entry_id"]),
            tokens_before=int(data["tokens_before"]),
            details=data.get("details"),
            timestamp=timestamp,
        )
    if kind == "custom":
        return CustomEntry(
            id=entry_id,
            parent_id=parent_id,
            custom_type=str(data["custom_type"]),
            data=data.get("data"),
            timestamp=timestamp,
        )
    raise ValueError(f"未知的会话条目类型：{kind!r}")


class SessionStore(Protocol):
    """异步会话持久化协议，可由 PostgreSQL、Redis 或文件存储实现。"""

    async def load(self, session_id: str) -> SessionData | None: ...

    async def create(self, header: SessionHeader) -> None: ...

    async def append(self, session_id: str, entry: SessionEntry) -> None: ...

    async def list_ids(self) -> tuple[str, ...]: ...

    async def delete(self, session_id: str) -> None: ...


class InMemorySessionStore:
    """纯内存会话存储，用于单元测试或无持久化需求的短期运行。"""

    def __init__(self) -> None:
        self._headers: dict[str, SessionHeader] = {}
        self._entries: dict[str, list[SessionEntry]] = {}

    async def load(self, session_id: str) -> SessionData | None:
        header = self._headers.get(session_id)
        if header is None:
            return None
        return SessionData(header, tuple(self._entries[session_id]))

    async def create(self, header: SessionHeader) -> None:
        if header.id in self._headers:
            raise ValueError(f"会话已存在：{header.id}")
        self._headers[header.id] = header
        self._entries[header.id] = []

    async def append(self, session_id: str, entry: SessionEntry) -> None:
        if session_id not in self._entries:
            raise KeyError(f"会话不存在：{session_id}")
        self._entries[session_id].append(entry)

    async def list_ids(self) -> tuple[str, ...]:
        return tuple(self._headers)

    async def delete(self, session_id: str) -> None:
        self._headers.pop(session_id, None)
        self._entries.pop(session_id, None)


class JsonlSessionStore:
    """JSONL 文件会话存储，每个会话一个 `<session_id>.jsonl` 文件。"""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        if not _SAFE_SESSION_ID.fullmatch(session_id):
            raise ValueError(
                f"非法的 session_id：{session_id!r}（仅允许字母、数字、点、下划线、连字符）"
            )
        target = (self.directory / f"{session_id}.jsonl").resolve()
        if not target.is_relative_to(self.directory):
            raise ValueError(f"非法的 session_id：{session_id!r}")
        return target

    async def load(self, session_id: str) -> SessionData | None:
        path = self._path(session_id)
        if not path.is_file():
            return None
        # 不用 splitlines()：它会在 U+2028/U+2029/U+0085 处错误切分合法 JSON 字符串。
        raw = path.read_text(encoding="utf-8")
        lines = [line.rstrip("\r") for line in raw.split("\n") if line.strip()]
        if not lines:
            return None
        header = decode_header(json.loads(lines[0]))
        entries = tuple(decode_entry(json.loads(line)) for line in lines[1:])
        return SessionData(header, entries)

    async def create(self, header: SessionHeader) -> None:
        path = self._path(header.id)
        line = json.dumps(encode_header(header), ensure_ascii=False)
        try:
            with path.open("x", encoding="utf-8") as fh:
                fh.write(f"{line}\n")
        except FileExistsError:
            raise ValueError(f"会话已存在：{header.id}") from None

    async def append(self, session_id: str, entry: SessionEntry) -> None:
        path = self._path(session_id)
        if not path.is_file():
            raise KeyError(f"会话不存在：{session_id}")
        line = json.dumps(encode_entry(entry), ensure_ascii=False)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"{line}\n")

    async def list_ids(self) -> tuple[str, ...]:
        return tuple(sorted(p.stem for p in self.directory.glob("*.jsonl") if p.is_file()))

    async def delete(self, session_id: str) -> None:
        path = self._path(session_id)
        if path.exists():
            path.unlink()


@dataclass(frozen=True, slots=True)
class _BranchProjection:
    branch: tuple[SessionEntry, ...]
    compaction: CompactionEntry | None
    leading_system: tuple[MessageEntry, ...]
    pre_kept: tuple[MessageEntry, ...]
    post_entries: tuple[MessageEntry, ...]


class SessionManager:
    """维护单条会话的树状条目、活跃叶指针、压缩与上下文重建，参考 Pi `SessionManager`。"""

    def __init__(
        self,
        store: SessionStore,
        header: SessionHeader,
        entries: Sequence[SessionEntry] = (),
    ) -> None:
        self._store = store
        self.header = header
        self._entries: list[SessionEntry] = list(entries)
        self._by_id: dict[str, SessionEntry] = {e.id: e for e in self._entries}
        self._leaf_id: str | None = self._entries[-1].id if self._entries else None

    @classmethod
    async def open(
        cls,
        store: SessionStore,
        session_id: str,
        *,
        parent_session: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SessionManager:
        """打开已有会话；不存在时创建新会话。"""
        existing = await store.load(session_id)
        if existing is not None:
            return cls(store, existing.header, existing.entries)
        header = SessionHeader(
            id=session_id,
            parent_session=parent_session,
            metadata=dict(metadata or {}),
        )
        await store.create(header)
        return cls(store, header, ())

    @property
    def session_id(self) -> str:
        return self.header.id

    @property
    def leaf_id(self) -> str | None:
        return self._leaf_id

    @property
    def entries(self) -> tuple[SessionEntry, ...]:
        return tuple(self._entries)

    def get_entry(self, entry_id: str) -> SessionEntry | None:
        return self._by_id.get(entry_id)

    def branch(self, entry_id: str | None) -> None:
        """把活跃叶节点切到指定历史节点（`None` 回到根），不删除既有分支。"""
        if entry_id is not None and entry_id not in self._by_id:
            raise KeyError(f"会话节点不存在：{entry_id}")
        self._leaf_id = entry_id

    async def append_message(self, message: AgentMessage) -> MessageEntry:
        entry = MessageEntry(id=_new_entry_id(), parent_id=self._leaf_id, message=message)
        await self._append(entry)
        return entry

    async def append_messages(self, messages: Sequence[AgentMessage]) -> tuple[MessageEntry, ...]:
        added = [await self.append_message(msg) for msg in messages]
        return tuple(added)

    async def append_compaction(
        self,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
        *,
        details: Any = None,
    ) -> CompactionEntry:
        active_branch = self.get_branch()
        target_idx = next(
            (idx for idx, e in enumerate(active_branch) if e.id == first_kept_entry_id),
            None,
        )
        if target_idx is None:
            raise KeyError(f"first_kept_entry_id 不在当前分支上：{first_kept_entry_id}")
        first_kept_msg = next(
            (
                e.message
                for e in active_branch[target_idx:]
                if isinstance(e, MessageEntry) and not isinstance(e.message, CustomMessage)
            ),
            None,
        )
        if isinstance(first_kept_msg, ToolResultMessage):
            raise ValueError(
                f"first_kept_entry_id 不能落在孤儿 ToolResultMessage 边界上：{first_kept_entry_id}"
            )
        entry = CompactionEntry(
            id=_new_entry_id(),
            parent_id=self._leaf_id,
            summary=summary,
            first_kept_entry_id=first_kept_entry_id,
            tokens_before=tokens_before,
            details=details,
        )
        await self._append(entry)
        return entry

    async def append_custom(self, custom_type: str, data: Any = None) -> CustomEntry:
        entry = CustomEntry(
            id=_new_entry_id(), parent_id=self._leaf_id, custom_type=custom_type, data=data
        )
        await self._append(entry)
        return entry

    def get_branch(self, leaf_id: str | None = None) -> tuple[SessionEntry, ...]:
        """返回从根节点到指定叶节点（默认当前叶）的有序路径。"""
        cursor = self._leaf_id if leaf_id is None else leaf_id
        if cursor is None:
            return ()
        if cursor not in self._by_id:
            raise KeyError(f"会话节点不存在：{cursor}")
        path: list[SessionEntry] = []
        visited: set[str] = set()
        while cursor is not None:
            if cursor in visited:
                raise ValueError(f"会话树存在环：{cursor}")
            visited.add(cursor)
            entry = self._by_id[cursor]
            path.append(entry)
            cursor = entry.parent_id
        path.reverse()
        return tuple(path)

    async def fork(
        self, new_session_id: str, *, from_entry_id: str | None = None
    ) -> SessionManager:
        """从指定节点（默认当前叶）复制当前分支到新会话。"""
        branch_entries = self.get_branch(from_entry_id)
        header = SessionHeader(
            id=new_session_id,
            parent_session=self.session_id,
            metadata=dict(self.header.metadata),
        )
        await self._store.create(header)
        forked = SessionManager(self._store, header, ())
        for entry in branch_entries:
            await forked._append(entry)
        return forked

    def build_context(
        self,
        *,
        system_prompt: str | None = None,
        leaf_id: str | None = None,
        summary_header: str = "以下是更早对话的上下文摘要，请基于此继续完成当前任务：",
    ) -> tuple[AgentMessage, ...]:
        """按当前活跃分支重建发给模型的消息序列，对齐 Pi `buildContextEntries`。

        遇到最近的 `CompactionEntry` 时，保留开头系统消息、插入摘要消息，拼接快照之前自
        `first_kept_entry_id` 起的保留消息，并无条件保留快照之后追加的全部新消息。
        """
        messages, _ = self._build_context_with_boundary(
            system_prompt=system_prompt,
            leaf_id=leaf_id,
            summary_header=summary_header,
        )
        return messages

    def estimate_context_tokens(
        self,
        *,
        system_prompt: str | None = None,
        leaf_id: str | None = None,
    ) -> ContextUsageEstimate:
        """估算当前投影上下文的 token 规模，只信任最新压缩快照之后的助手 `usage`。"""
        messages, valid_usage_from = self._build_context_with_boundary(
            system_prompt=system_prompt,
            leaf_id=leaf_id,
        )
        return estimate_context_tokens(messages, valid_usage_from=valid_usage_from)

    async def compact(
        self,
        *,
        model: ModelClient,
        keep_recent_tokens: int = 20000,
        custom_instructions: str | None = None,
        tool_result_max_chars: int = DEFAULT_TOOL_SUMMARY_CHARS,
    ) -> CompactionEntry | None:
        """在回合间隙对当前分支执行增量 LLM 摘要压缩并落盘为 `CompactionEntry`。

        无可压缩段落或叶节点已是压缩记录时返回 `None`。
        """
        proj = self._project_branch(None)
        if not proj.branch or isinstance(proj.branch[-1], CompactionEntry):
            return None

        active_entries = (*proj.pre_kept, *proj.post_entries)
        if not active_entries:
            return None

        previous_summary = proj.compaction.summary if proj.compaction is not None else None
        tokens_before = self.estimate_context_tokens().tokens
        summary = await summarize_messages(
            tuple(e.message for e in active_entries),
            model=model,
            keep_recent_tokens=keep_recent_tokens,
            previous_summary=previous_summary,
            custom_instructions=custom_instructions,
            tool_result_max_chars=tool_result_max_chars,
        )
        if summary is None:
            return None

        first_kept_entry_id = active_entries[summary.first_kept_index].id
        return await self.append_compaction(
            summary.summary,
            first_kept_entry_id=first_kept_entry_id,
            tokens_before=tokens_before,
            details={"usage": asdict(summary.usage)},
        )

    def _project_branch(self, leaf_id: str | None) -> _BranchProjection:
        branch = self.get_branch(leaf_id)
        compaction_idx: int | None = None
        for idx in range(len(branch) - 1, -1, -1):
            if isinstance(branch[idx], CompactionEntry):
                compaction_idx = idx
                break

        if compaction_idx is None:
            all_messages = tuple(e for e in branch if isinstance(e, MessageEntry))
            return _BranchProjection(
                branch=branch,
                compaction=None,
                leading_system=(),
                pre_kept=(),
                post_entries=all_messages,
            )

        compaction = branch[compaction_idx]
        assert isinstance(compaction, CompactionEntry)

        leading_system: list[MessageEntry] = []
        leading_ids: set[str] = set()
        for entry in branch:
            if isinstance(entry, MessageEntry) and isinstance(entry.message, SystemMessage):
                leading_system.append(entry)
                leading_ids.add(entry.id)
            elif isinstance(entry, MessageEntry):
                break

        pre_kept: list[MessageEntry] = []
        kept_started = False
        for entry in branch[:compaction_idx]:
            if entry.id == compaction.first_kept_entry_id:
                kept_started = True
            if kept_started and isinstance(entry, MessageEntry) and entry.id not in leading_ids:
                pre_kept.append(entry)

        # 独立于 first_kept_entry_id，无条件保留压缩快照之后追加的全部新消息，对齐 Pi。
        post_entries = tuple(
            entry
            for entry in branch[compaction_idx + 1 :]
            if isinstance(entry, MessageEntry) and entry.id not in leading_ids
        )
        return _BranchProjection(
            branch=branch,
            compaction=compaction,
            leading_system=tuple(leading_system),
            pre_kept=tuple(pre_kept),
            post_entries=post_entries,
        )

    def _build_context_with_boundary(
        self,
        *,
        system_prompt: str | None = None,
        leaf_id: str | None = None,
        summary_header: str = "以下是更早对话的上下文摘要，请基于此继续完成当前任务：",
    ) -> tuple[tuple[AgentMessage, ...], int]:
        proj = self._project_branch(leaf_id)
        messages: list[AgentMessage] = []
        if proj.compaction is None:
            messages.extend(e.message for e in proj.post_entries)
            valid_usage_from = 0
        else:
            messages.extend(e.message for e in proj.leading_system)
            messages.append(
                UserMessage.of(
                    f"{summary_header}\n\n"
                    f"<compaction_summary>\n{proj.compaction.summary}\n</compaction_summary>"
                )
            )
            messages.extend(e.message for e in proj.pre_kept)
            valid_usage_from = len(messages)
            messages.extend(e.message for e in proj.post_entries)

        if system_prompt and not (messages and isinstance(messages[0], SystemMessage)):
            messages.insert(0, SystemMessage(system_prompt))
            if proj.compaction is not None:
                valid_usage_from += 1
        return tuple(messages), valid_usage_from

    async def _append(self, entry: SessionEntry) -> None:
        await self._store.append(self.session_id, entry)
        self._entries.append(entry)
        self._by_id[entry.id] = entry
        self._leaf_id = entry.id
