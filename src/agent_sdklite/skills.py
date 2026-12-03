"""Skills 加载与渐进披露，对齐 Pi `skills.ts` 与 Agent Skills 规范。

必须由调用方显式传入目录或 Markdown 文件路径，不隐式扫描宿主机全局目录。系统提示只列
`<available_skills>` 目录摘要，模型按需通过 `load_skill` 工具读取正文与目录内的附带资源，
或由调用方通过 `/skill:<name>` 显式展开。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agent_looplite import AgentTool, AgentToolResult, TextContent, ToolUpdate

from ._frontmatter import parse_frontmatter

MAX_SKILL_NAME_LENGTH = 64
MAX_SKILL_DESCRIPTION_LENGTH = 1024
DEFAULT_MAX_SKILL_FILE_BYTES = 256 * 1024

_NAME_RE = re.compile(r"^[a-z0-9-]+$")
_SKIPPED_DIRS = frozenset({".git", ".venv", "node_modules", "__pycache__"})
_SKILL_CMD_RE = re.compile(r"^/skill:([^\s]+)(?:\s+(.*))?$", re.S)


@dataclass(frozen=True, slots=True)
class SkillDiagnostic:
    kind: Literal["warning", "collision"]
    message: str
    path: Path
    winner_path: Path | None = None


@dataclass(frozen=True, slots=True)
class Skill:
    """单个 skill 的元信息，正文与附带资源在需要时才读取。"""

    name: str
    description: str
    file_path: Path
    base_dir: Path
    disable_model_invocation: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def read_body(self, *, max_bytes: int | None = None) -> str:
        """读取去掉 frontmatter 后的完整正文；指定 `max_bytes` 时限制源文件字节上限。"""
        if max_bytes is not None:
            size = self.file_path.stat().st_size
            if size > max_bytes:
                raise ValueError(
                    f"skill 正文文件过大（{size} 字节，上限 {max_bytes} 字节）：{self.name}"
                )
        _, body = parse_frontmatter(self.file_path.read_text(encoding="utf-8"))
        return body

    def read_resource(
        self, relative_path: str, *, max_bytes: int = DEFAULT_MAX_SKILL_FILE_BYTES
    ) -> str:
        """安全读取 skill 目录内的附带文件，拦截路径穿越、软链接逃逸与超大文件。"""
        cleaned = relative_path.strip()
        if not cleaned:
            raise ValueError("resource_path 不能为空")
        rel = Path(cleaned)
        if rel.is_absolute():
            raise ValueError("只允许读取 skill 目录内的相对路径")
        root = self.base_dir.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"路径超出 skill 目录范围：{relative_path}")
        if not target.exists():
            raise FileNotFoundError(f"资源不存在：{relative_path}")
        if not target.is_file():
            raise ValueError(f"目标不是文件：{relative_path}")
        size = target.stat().st_size
        if size > max_bytes:
            raise ValueError(f"资源文件过大（{size} 字节，上限 {max_bytes} 字节）：{relative_path}")
        return target.read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True)
class LoadSkillsResult:
    skills: tuple[Skill, ...]
    diagnostics: tuple[SkillDiagnostic, ...]


def load_skills(paths: Sequence[str | Path]) -> LoadSkillsResult:
    """从显式给定的目录或文件加载全部 skill。

    同名冲突时先加载者胜出，并记录 `collision` 诊断；通过软链接指向同一个真实文件时静默去重。
    缺少 `description` 的 skill 会被跳过并记 `warning` 诊断，对齐 Pi。
    """
    by_name: dict[str, Skill] = {}
    seen_real_paths: set[Path] = set()
    diagnostics: list[SkillDiagnostic] = []

    for raw in paths:
        path = Path(raw).expanduser()
        if not path.exists():
            diagnostics.append(SkillDiagnostic("warning", "skill 路径不存在", path))
            continue
        if path.is_file() and path.suffix.lower() != ".md":
            diagnostics.append(SkillDiagnostic("warning", "skill 路径不是 Markdown 文件", path))
            continue
        files = _discover_skill_files(path)
        for skill_file in files:
            real_path = skill_file.resolve()
            if real_path in seen_real_paths:
                continue
            skill, file_diags = _load_one_skill(
                skill_file, check_dir_name=skill_file.name == "SKILL.md"
            )
            diagnostics.extend(file_diags)
            if skill is None:
                continue
            existing = by_name.get(skill.name)
            if existing is not None:
                diagnostics.append(
                    SkillDiagnostic(
                        "collision",
                        f'skill 名称 "{skill.name}" 冲突，保留先加载的版本',
                        skill.file_path,
                        winner_path=existing.file_path,
                    )
                )
                continue
            by_name[skill.name] = skill
            seen_real_paths.add(real_path)

    return LoadSkillsResult(tuple(by_name.values()), tuple(diagnostics))


def resolve_skill(skills: Sequence[Skill], name: str) -> Skill | None:
    """按名称精确查找 skill。"""
    candidate = name.strip()
    if not candidate:
        return None
    return next((skill for skill in skills if skill.name == candidate), None)


def format_skills_for_prompt(
    skills: Sequence[Skill],
    *,
    tool_name: str = "load_skill",
    include_location: bool = False,
) -> str:
    """生成对齐 Pi 的 `<available_skills>` 索引段。跳过 `disable_model_invocation=True` 的条目。"""
    visible = [skill for skill in skills if not skill.disable_model_invocation]
    if not visible:
        return ""

    lines = [
        "The following skills provide specialized instructions for specific tasks.",
        f'Use the "{tool_name}" tool to load a skill when the task matches its description.',
        "",
        "<available_skills>",
    ]
    for skill in visible:
        lines.append("  <skill>")
        lines.append(f"    <name>{_escape_xml(skill.name)}</name>")
        lines.append(f"    <description>{_escape_xml(skill.description)}</description>")
        if include_location:
            lines.append(f"    <location>{_escape_xml(str(skill.file_path))}</location>")
        lines.append("  </skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


def expand_skill_command(
    text: str,
    skills: Sequence[Skill],
    *,
    include_location: bool = False,
) -> str:
    """展开 Pi 风格的 `/skill:<name> [args]` 命令。

    即使 `disable_model_invocation=True` 也能显式展开；默认不输出宿主机路径 `location`。
    """
    match = _SKILL_CMD_RE.match(text.strip())
    if match is None:
        return text
    skill_name, args = match.group(1), (match.group(2) or "").strip()
    skill = resolve_skill(skills, skill_name)
    if skill is None:
        return text
    body = skill.read_body().strip()
    attrs = f'name="{_escape_xml(skill.name)}"'
    if include_location:
        attrs += f' location="{_escape_xml(str(skill.file_path))}"'
    block = f"<skill {attrs}>\n{body}\n</skill>"
    return f"{block}\n\n{args}" if args else block


def build_load_skill_tool(
    skills: Sequence[Skill],
    *,
    name: str = "load_skill",
    description: str | None = None,
    allow_resources: bool = True,
    max_bytes: int = DEFAULT_MAX_SKILL_FILE_BYTES,
) -> AgentTool:
    """构造按需读取 skill 正文与附带资源的 `AgentTool`。

    自动过滤 `disable_model_invocation=True` 的条目，模型无法通过本工具读取禁用的 skill。
    """
    visible_skills = tuple(s for s in skills if not s.disable_model_invocation)
    available_names = [s.name for s in visible_skills]
    properties: dict[str, Any] = {
        "skill_name": {
            "type": "string",
            "description": "要加载的 skill 名称。",
        }
    }
    if allow_resources:
        properties["resource_path"] = {
            "type": "string",
            "description": (
                "可选。读取该 skill 目录内的相对路径附带文件（如 references/guide.md）；"
                "省略时返回 SKILL.md 正文。"
            ),
        }
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": ["skill_name"],
        "additionalProperties": False,
    }

    async def execute(
        tool_call_id: str, params: dict[str, Any], on_update: ToolUpdate
    ) -> AgentToolResult:
        requested = str(params.get("skill_name") or "").strip()
        skill = resolve_skill(visible_skills, requested)
        if skill is None:
            hint = ", ".join(available_names) if available_names else "(none)"
            return _error_result(f'Skill "{requested}" not found. Available skills: {hint}')
        resource_path = params.get("resource_path")
        if resource_path and not allow_resources:
            return _error_result("当前不允许读取 skill 附带资源")
        try:
            if resource_path:
                content = skill.read_resource(str(resource_path), max_bytes=max_bytes)
            else:
                content = skill.read_body(max_bytes=max_bytes)
        except (OSError, ValueError) as exc:
            return _error_result(str(exc))
        return AgentToolResult.of(
            content,
            details={
                "skill": skill.name,
                "resource_path": str(resource_path) if resource_path else None,
            },
        )

    return AgentTool(
        name=name,
        description=description or "按名称加载指定 skill 的完整指令或目录内附带参考文件。",
        parameters=parameters,
        execute=execute,
        label=name,
    )


def _discover_skill_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() == ".md" else []
    found: list[Path] = []
    _walk_skills(path, visited=set(), found=found)
    return found


def _walk_skills(directory: Path, *, visited: set[Path], found: list[Path]) -> None:
    """递归扫描 `SKILL.md`；跟随目录软链接并通过真实路径防循环。"""
    try:
        real = directory.resolve()
    except OSError:
        return
    if real in visited:
        return
    visited.add(real)

    direct = directory / "SKILL.md"
    if direct.is_file():
        # 含 SKILL.md 的目录视为单个 skill 根，不再深入其子目录扫描。
        found.append(direct)
        return

    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return

    for entry in entries:
        if entry.name.startswith(".") or entry.name in _SKIPPED_DIRS:
            continue
        try:
            if entry.is_dir():
                _walk_skills(entry, visited=visited, found=found)
        except OSError:
            continue


def _load_one_skill(
    skill_file: Path, *, check_dir_name: bool
) -> tuple[Skill | None, list[SkillDiagnostic]]:
    diagnostics: list[SkillDiagnostic] = []
    try:
        raw = skill_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        diagnostics.append(SkillDiagnostic("warning", f"读取失败：{exc}", skill_file))
        return None, diagnostics

    frontmatter, _ = parse_frontmatter(raw)
    parent_name = skill_file.parent.name
    default_name = parent_name if skill_file.name == "SKILL.md" else skill_file.stem
    raw_name = frontmatter.get("name")
    name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else default_name

    raw_description = frontmatter.get("description")
    description = str(raw_description).strip() if isinstance(raw_description, str) else ""
    if not description:
        diagnostics.append(SkillDiagnostic("warning", "缺少 description，已跳过", skill_file))
        return None, diagnostics
    if len(description) > MAX_SKILL_DESCRIPTION_LENGTH:
        diagnostics.append(
            SkillDiagnostic(
                "warning",
                f"description 超过 {MAX_SKILL_DESCRIPTION_LENGTH} 字符（{len(description)}）",
                skill_file,
            )
        )

    for error in _validate_name(name, parent_name, check_dir_name=check_dir_name):
        diagnostics.append(SkillDiagnostic("warning", error, skill_file))

    disable_flag = frontmatter.get("disable-model-invocation") is True
    extra_metadata = frontmatter.get("metadata")
    metadata = dict(extra_metadata) if isinstance(extra_metadata, dict) else {}
    return (
        Skill(
            name=name,
            description=description,
            file_path=skill_file.resolve(),
            base_dir=skill_file.parent.resolve(),
            disable_model_invocation=disable_flag,
            metadata=metadata,
        ),
        diagnostics,
    )


def _validate_name(name: str, parent_name: str, *, check_dir_name: bool) -> list[str]:
    errors: list[str] = []
    if len(name) > MAX_SKILL_NAME_LENGTH:
        errors.append(f"name 超过 {MAX_SKILL_NAME_LENGTH} 字符（{len(name)}）")
    if not _NAME_RE.fullmatch(name):
        errors.append("name 包含非法字符（仅允许小写字母、数字和连字符）")
    if name.startswith("-") or name.endswith("-"):
        errors.append("name 不能以连字符开头或结尾")
    if "--" in name:
        errors.append("name 不能包含连续连字符")
    if check_dir_name and name != parent_name:
        errors.append(f'name "{name}" 与目录名 "{parent_name}" 不一致')
    return errors


def _escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _error_result(text: str) -> AgentToolResult:
    return AgentToolResult(content=(TextContent(text),), is_error=True)
