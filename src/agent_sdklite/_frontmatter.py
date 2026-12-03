"""零依赖 YAML frontmatter 解析器，供 `skills` 和 `prompts` 共用。

支持 Agent Skills 与提示词模板规范使用的 frontmatter 子集：标量键值对、引号字符串、布尔值、
空值、数字、行内注释、块标量（`|`/`>`）、列表和嵌套映射。行结束符统一按 `\\n` 处理，
并剥除 UTF-8 BOM。
"""

from __future__ import annotations

import json
import re
from typing import Any

_KEY_LINE = re.compile(r"^([A-Za-z0-9_.-]+)\s*:\s*(.*)$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?[0-9]+\.[0-9]+$")


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """解析开头的 `---` frontmatter，返回 `(元数据字典, 正文)`。没有时返回 `({}, 原文)`。"""
    normalized = content.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].rstrip(" \t") != "---":
        return {}, normalized

    end_index: int | None = None
    for index in range(1, len(lines)):
        if lines[index].rstrip(" \t") == "---":
            end_index = index
            break
    if end_index is None:
        return {}, normalized

    yaml_lines = lines[1:end_index]
    body = "\n".join(lines[end_index + 1 :]).strip()
    return _parse_mapping(yaml_lines), body


def _parse_mapping(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    index = 0
    total = len(lines)
    while index < total:
        raw = lines[index]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        match = _KEY_LINE.match(raw)
        if match is None:
            index += 1
            continue
        key = match.group(1)
        rest = _strip_inline_comment(match.group(2).strip())
        index += 1

        if rest in ("|", "|-", "|+", ">", ">-", ">+"):
            block_lines, index = _collect_indented(lines, index)
            result[key] = _render_block_scalar(block_lines, folded=rest.startswith(">"))
            continue

        if rest:
            result[key] = _parse_scalar(rest)
            continue

        nested_lines, next_index = _collect_indented(lines, index)
        if not nested_lines:
            # 兼容键后紧跟无缩进 `- item` 的常见 YAML 列表写法。
            flat_items, flat_next = _collect_flat_list(lines, index)
            if flat_items:
                result[key] = [_parse_scalar(item) for item in flat_items]
                index = flat_next
            else:
                result[key] = None
            continue

        index = next_index
        dedented = _dedent_lines(nested_lines)
        first_non_empty = next(
            (ln.strip() for ln in dedented if ln.strip() and not ln.strip().startswith("#")),
            "",
        )
        if first_non_empty.startswith("- "):
            result[key] = [
                _parse_scalar(ln.strip()[2:].strip())
                for ln in dedented
                if ln.strip().startswith("- ")
            ]
        else:
            result[key] = _parse_mapping(dedented)
    return result


def _collect_indented(lines: list[str], start: int) -> tuple[list[str], int]:
    collected: list[str] = []
    index = start
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            collected.append("")
            index += 1
            continue
        if line[0] in (" ", "\t"):
            collected.append(line)
            index += 1
            continue
        break
    while collected and not collected[-1].strip():
        collected.pop()
    return collected, index


def _collect_flat_list(lines: list[str], start: int) -> tuple[list[str], int]:
    items: list[str] = []
    index = start
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        if line.startswith("- "):
            items.append(line[2:].strip())
            index += 1
            continue
        break
    return items, index


def _dedent_lines(lines: list[str]) -> list[str]:
    """仅剥离公共最小缩进，保留子级相对缩进，避免嵌套列表与多层映射丢失层级。"""
    indents = [len(ln) - len(ln.lstrip(" \t")) for ln in lines if ln.strip()]
    base_indent = min(indents) if indents else 0
    return [ln[base_indent:] if len(ln) >= base_indent else "" for ln in lines]


def _render_block_scalar(lines: list[str], *, folded: bool) -> str:
    dedented = _dedent_lines(lines)
    if not folded:
        return "\n".join(dedented)
    paragraphs: list[str] = []
    current: list[str] = []
    for line in dedented:
        if not line.strip():
            if current:
                paragraphs.append(" ".join(current))
                current = []
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs)


def _strip_inline_comment(value: str) -> str:
    """剥离引号外、前面带空白的 `#` 行内注释（按 YAML 规则保留 `http://a#b`）。"""
    quote: str | None = None
    escaped = False
    for index, char in enumerate(value):
        if quote == '"':
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quote = None
        elif quote == "'":
            if char == "'":
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.rstrip()


def _parse_scalar(value: str) -> Any:
    cleaned = _strip_inline_comment(value.strip())
    if not cleaned:
        return None
    if cleaned.startswith("[") and cleaned.endswith("]"):
        inner = cleaned[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in _split_inline_list(inner)]
    if len(cleaned) >= 2 and cleaned[0] == "'" and cleaned[-1] == "'":
        return cleaned[1:-1].replace("''", "'")
    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
        try:
            return json.loads(cleaned)
        except ValueError:
            return cleaned[1:-1]
    lower = cleaned.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "~"):
        return None
    if _INT_RE.fullmatch(cleaned):
        return int(cleaned)
    if _FLOAT_RE.fullmatch(cleaned):
        return float(cleaned)
    return cleaned


def _split_inline_list(text: str) -> list[str]:
    items: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for char in text:
        if quote == '"':
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quote = None
        elif quote == "'":
            current.append(char)
            if char == "'":
                quote = None
        elif char in ("'", '"'):
            quote = char
            current.append(char)
        elif char == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        items.append("".join(current))
    return items
