from __future__ import annotations

from pathlib import Path

from agent_sdklite import (
    PromptTemplate,
    build_system_prompt,
    expand_prompt_template,
    load_prompt_templates,
    parse_command_args,
    substitute_args,
)


def test_parse_command_args_and_substitute() -> None:
    assert parse_command_args("foo \"bar baz\" '' 'a b'") == ["foo", "bar baz", "", "a b"]

    tpl = "1=$1 2=${2:-def} all=$ARGUMENTS slice=${@:2:2} rest=${@:3}"
    assert substitute_args(tpl, ["a", "b", "c", "d"]) == "1=a 2=b all=a b c d slice=b c rest=c d"
    assert substitute_args(tpl, ["only"]) == "1=only 2=def all=only slice= rest="
    # 参数本身包含 $1 时不能被二次展开。
    assert substitute_args("A=$1 B=$2", ["$2", "real"]) == "A=$2 B=real"


def test_load_and_expand_prompt_templates(tmp_path: Path) -> None:
    (tmp_path / "review.md").write_text(
        "---\ndescription: 代码评审\nargument-hint: <file> [focus]\n---\n\n"
        "评审 $1，重点关注 ${2:-安全性}。\n",
        encoding="utf-8",
    )
    (tmp_path / "quick.md").write_text(
        "直接写出第一行作为默认描述的内容。\n处理：$@\n",
        encoding="utf-8",
    )
    (tmp_path / "not_md.txt").write_text("ignore", encoding="utf-8")

    # 软链接指向同一模板文件应静默去重，非 .md 显式路径记录诊断。
    alias_dir = tmp_path / "alias"
    alias_dir.mkdir()
    (alias_dir / "review.md").symlink_to(tmp_path / "review.md")

    res = load_prompt_templates([tmp_path, alias_dir, tmp_path / "not_md.txt"])
    assert len(res.diagnostics) == 1
    assert "不是 Markdown" in res.diagnostics[0].message

    by_name = {t.name: t for t in res.templates}
    assert by_name["review"].description == "代码评审"
    assert by_name["review"].argument_hint == "<file> [focus]"
    assert by_name["quick"].description == "直接写出第一行作为默认描述的内容。"

    assert (
        expand_prompt_template("/review app.py 性能", res.templates)
        == "评审 app.py，重点关注 性能。"
    )
    assert (
        expand_prompt_template('/review "src/a b.py"', res.templates)
        == "评审 src/a b.py，重点关注 安全性。"
    )
    assert expand_prompt_template("/unknown foo", res.templates) == "/unknown foo"


def test_build_system_prompt_ordering() -> None:
    prompt = build_system_prompt(
        static_sections=["静态规则", "  "],
        skills_section="<available_skills/>",
        dynamic_sections=["日期：2026-12-03", ""],
    )
    assert prompt == "静态规则\n\n<available_skills/>\n\n日期：2026-12-03"


def test_inline_prompt_template_object() -> None:
    tpl = PromptTemplate(name="hello", description="问候", content="你好，${1:-世界}")
    assert expand_prompt_template("/hello", [tpl]) == "你好，世界"
