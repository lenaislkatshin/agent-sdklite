"""提示词模板与前缀缓存友好的系统提示拼装，参数解析与替换对齐 Pi `prompt-templates.ts`。

支持 Markdown 模板扫描、Pi 风格位置参数替换（`$1`、`$@`、`$ARGUMENTS`、`${1:-default}`、
`${@:N}`、`${@:N:L}`）以及 `/模板名 参数` 展开。不隐式扫描宿主机全局目录。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ._frontmatter import parse_frontmatter

_SUBSTITUTE_RE = re.compile(
    r"\$\{(\d+|ARGUMENTS|@):-([^}]*)\}|\$\{@:(\d+)(?::(\d+))?\}|\$(ARGUMENTS|@|\d+)"
)
# 排除含冒号的命令名，避免与 `/skill:<name>` 冲突。
_TEMPLATE_CMD_RE = re.compile(r"^/([^\s:]+)(?:\s+(.*))?$", re.S)


@dataclass(frozen=True, slots=True)
class PromptDiagnostic:
    message: str
    path: Path


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    description: str
    content: str
    file_path: Path | None = None
    argument_hint: str | None = None


@dataclass(frozen=True, slots=True)
class LoadPromptsResult:
    templates: tuple[PromptTemplate, ...]
    diagnostics: tuple[PromptDiagnostic, ...]


def parse_command_args(args_string: str) -> list[str]:
    """按类 shell 规则切分参数，支持单双引号与空引号参数（`""` / `''`），对齐 Pi。"""
    args: list[str] = []
    current: list[str] = []
    has_token = False
    quote: str | None = None

    for char in args_string:
        if quote is not None:
            if char == quote:
                quote = None
            else:
                current.append(char)
        elif char in ('"', "'"):
            quote = char
            has_token = True
        elif char.isspace():
            if has_token:
                args.append("".join(current))
                current = []
                has_token = False
        else:
            current.append(char)
            has_token = True

    if has_token:
        args.append("".join(current))
    return args


def substitute_args(content: str, args: Sequence[str]) -> str:
    """单趟替换模板参数占位符，参数值本身含 `$1` 等字面量时不会被二次展开。"""
    all_args = " ".join(args)

    def replace(match: re.Match[str]) -> str:
        default_target, default_value, slice_start, slice_len, simple = match.groups()
        if default_target is not None:
            if default_target in ("@", "ARGUMENTS"):
                value = all_args
            else:
                idx = int(default_target) - 1
                value = args[idx] if 0 <= idx < len(args) else ""
            return value if value else default_value

        if slice_start is not None:
            start = max(0, int(slice_start) - 1)
            if slice_len is not None:
                length = int(slice_len)
                return " ".join(args[start : start + length])
            return " ".join(args[start:])

        if simple in ("@", "ARGUMENTS"):
            return all_args
        idx = int(simple) - 1
        return args[idx] if 0 <= idx < len(args) else ""

    return _SUBSTITUTE_RE.sub(replace, content)


def load_prompt_templates(paths: Sequence[str | Path]) -> LoadPromptsResult:
    """从显式给定的目录或 `.md` 文件加载提示词模板。同名冲突时先加载者胜出，软链接静默去重。"""
    by_name: dict[str, PromptTemplate] = {}
    seen_real_paths: set[Path] = set()
    diagnostics: list[PromptDiagnostic] = []

    for raw in paths:
        path = Path(raw).expanduser()
        if not path.exists():
            diagnostics.append(PromptDiagnostic("提示词模板路径不存在", path))
            continue
        if path.is_file() and path.suffix.lower() != ".md":
            diagnostics.append(PromptDiagnostic("提示词模板路径不是 Markdown 文件", path))
            continue
        files = _discover_template_files(path)
        for file_path in files:
            real_path = file_path.resolve()
            if real_path in seen_real_paths:
                continue
            template, diag = _load_one_template(file_path)
            if diag is not None:
                diagnostics.append(diag)
            if template is None:
                continue
            if template.name in by_name:
                diagnostics.append(
                    PromptDiagnostic(
                        f'提示词模板名 "{template.name}" 冲突，保留先加载版本', file_path
                    )
                )
                continue
            by_name[template.name] = template
            seen_real_paths.add(real_path)

    return LoadPromptsResult(tuple(by_name.values()), tuple(diagnostics))


def expand_prompt_template(text: str, templates: Sequence[PromptTemplate]) -> str:
    """展开 `/<name> [args]` 命令；未知命令或非斜杠开头时原样返回。"""
    stripped = text.strip()
    match = _TEMPLATE_CMD_RE.match(stripped)
    if match is None:
        return text
    name, raw_args = match.group(1), match.group(2) or ""
    template = next((t for t in templates if t.name == name), None)
    if template is None:
        return text
    return substitute_args(template.content, parse_command_args(raw_args))


def build_system_prompt(
    *,
    static_sections: Sequence[str] = (),
    skills_section: str = "",
    dynamic_sections: Sequence[str] = (),
    separator: str = "\n\n",
) -> str:
    """前缀缓存友好的系统提示拼装：静态规则和稳定技能段固定在前，动态上下文放末尾。"""
    parts: list[str] = []
    for section in static_sections:
        cleaned = section.strip()
        if cleaned:
            parts.append(cleaned)
    if skills_section.strip():
        parts.append(skills_section.strip())
    for section in dynamic_sections:
        cleaned = section.strip()
        if cleaned:
            parts.append(cleaned)
    return separator.join(parts)


def _discover_template_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() == ".md" else []
    return sorted(
        (
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix.lower() == ".md" and not item.name.startswith(".")
        ),
        key=lambda p: p.name,
    )


def _load_one_template(file_path: Path) -> tuple[PromptTemplate | None, PromptDiagnostic | None]:
    try:
        raw = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, PromptDiagnostic(f"读取失败：{exc}", file_path)

    frontmatter, body = parse_frontmatter(raw)
    raw_desc = frontmatter.get("description")
    if isinstance(raw_desc, str) and raw_desc.strip():
        description = raw_desc.strip()
    else:
        first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
        description = first_line[:60] + ("..." if len(first_line) > 60 else "")

    raw_hint = frontmatter.get("argument-hint") or frontmatter.get("argument_hint")
    hint = str(raw_hint).strip() if isinstance(raw_hint, str) and raw_hint.strip() else None

    return (
        PromptTemplate(
            name=file_path.stem,
            description=description,
            content=body,
            file_path=file_path.resolve(),
            argument_hint=hint,
        ),
        None,
    )
