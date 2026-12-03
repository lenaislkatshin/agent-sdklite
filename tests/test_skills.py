from __future__ import annotations

from pathlib import Path

import pytest
from agent_looplite import Agent
from agent_looplite.testing import ScriptedModel, call, text_reply, tool_reply

from agent_sdklite import (
    build_load_skill_tool,
    expand_skill_command,
    format_skills_for_prompt,
    load_skills,
)


def _write_skill(
    root: Path,
    dir_name: str,
    *,
    name: str | None = None,
    description: str | None = "用于测试的技能说明。",
    disable_model_invocation: bool = False,
    body: str = "# 指南\n按步骤执行。",
) -> Path:
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    fm_lines = ["---"]
    if name is not None:
        fm_lines.append(f"name: {name}")
    if description is not None:
        fm_lines.append(f"description: {description}")
    if disable_model_invocation:
        fm_lines.append("disable-model-invocation: true")
    fm_lines.append("---")
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("\n".join(fm_lines) + "\n\n" + body + "\n", encoding="utf-8")
    return skill_dir


def test_load_skills_validation_collision_and_symlink_traversal(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_linked_only = tmp_path / "linked_only"
    dir_linked_only.mkdir()

    _write_skill(dir_a, "sql-guide", name="sql-guide", description="SQL 查询规范")
    _write_skill(dir_a, "no-desc", name="no-desc", description=None)
    _write_skill(dir_a, "bad_dir", name="Wrong--Name", description="非法名仍保留但发警告")
    _write_skill(dir_b, "sql-guide", name="sql-guide", description="重复项应被丢弃")
    # 指向已加载 skill 的软链接应被跟随并静默去重，不报冲突。
    (dir_b / "sql-alias").symlink_to(dir_a / "sql-guide")
    # 仅通过软链接目录访问时，必须能够正常加载，且软链接环不能死循环。
    (dir_linked_only / "sql-guide").symlink_to(dir_a / "sql-guide")
    (dir_linked_only / "loop").symlink_to(dir_linked_only)

    linked_res = load_skills([dir_linked_only])
    assert [s.name for s in linked_res.skills] == ["sql-guide"]

    res = load_skills([dir_a, dir_b, tmp_path / "missing"])
    names = [s.name for s in res.skills]
    assert "sql-guide" in names
    assert "no-desc" not in names
    assert "Wrong--Name" in names
    assert next(s for s in res.skills if s.name == "sql-guide").description == "SQL 查询规范"

    collisions = [d for d in res.diagnostics if d.kind == "collision"]
    assert len(collisions) == 1
    assert collisions[0].winner_path == (dir_a / "sql-guide" / "SKILL.md").resolve()
    assert any("不存在" in d.message for d in res.diagnostics)
    assert any("缺少 description" in d.message for d in res.diagnostics)


def test_load_skills_explicit_standalone_md_and_non_md_warning(tmp_path: Path) -> None:
    standalone = tmp_path / "custom-rule.md"
    standalone.write_text("---\nname: custom-rule\ndescription: 单文件技能\n---\n内容\n")
    other = tmp_path / "notes.txt"
    other.write_text("not markdown")

    res = load_skills([standalone, other])
    assert [s.name for s in res.skills] == ["custom-rule"]
    assert len(res.diagnostics) == 1
    assert "不是 Markdown" in res.diagnostics[0].message


def test_format_skills_progressive_and_command(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "alpha",
        name="alpha",
        description="处理 <XML> & 特殊字符",
        body="规范正文",
    )
    _write_skill(
        tmp_path,
        "manual-only",
        name="manual-only",
        description="仅手动调用",
        disable_model_invocation=True,
        body="手动技能正文",
    )
    res = load_skills([tmp_path])

    prompt = format_skills_for_prompt(res.skills, tool_name="load_skill")
    assert "<name>alpha</name>" in prompt
    assert "&lt;XML&gt; &amp; 特殊字符" in prompt
    assert "<location>" not in prompt
    assert "manual-only" not in prompt

    prompt_with_loc = format_skills_for_prompt(res.skills, include_location=True)
    assert "<location>" in prompt_with_loc

    # disable_model_invocation=True 仍可通过 /skill:<name> 显式展开，且默认不暴露宿主机路径。
    expanded = expand_skill_command("/skill:manual-only 检查第 3 章", res.skills)
    assert expanded.startswith('<skill name="manual-only">')
    assert "location=" not in expanded
    assert "手动技能正文" in expanded
    assert expanded.endswith("检查第 3 章")

    expanded_with_loc = expand_skill_command(
        "/skill:manual-only", res.skills, include_location=True
    )
    assert "location=" in expanded_with_loc
    assert expand_skill_command("普通提问", res.skills) == "普通提问"


async def test_load_skill_tool_security_disable_invocation_and_body_size(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path / "skills",
        "data-guide",
        name="data-guide",
        description="数据查询口径",
        body="正文内容",
    )
    _write_skill(
        tmp_path / "skills",
        "manual-only",
        name="manual-only",
        description="禁止模型主动加载",
        disable_model_invocation=True,
        body="SECRET_MANUAL_BODY",
    )
    ref_dir = skill_dir / "references"
    ref_dir.mkdir()
    (ref_dir / "rules.md").write_text("附带规则", encoding="utf-8")

    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (ref_dir / "escape.md").symlink_to(outside)

    res = load_skills([tmp_path / "skills"])
    tool = build_load_skill_tool(res.skills, max_bytes=1024)

    model = ScriptedModel(
        [
            tool_reply(
                call("load_skill", {"skill_name": "data-guide"}),
                call(
                    "load_skill",
                    {"skill_name": "data-guide", "resource_path": "references/rules.md"},
                ),
                call("load_skill", {"skill_name": "data-guide", "resource_path": "../secret.txt"}),
                call(
                    "load_skill",
                    {"skill_name": "data-guide", "resource_path": "references/escape.md"},
                ),
                call("load_skill", {"skill_name": "manual-only"}),
                call("load_skill", {"skill_name": "unknown-skill"}),
            ),
            text_reply("完成"),
        ]
    )
    agent = Agent(model=model, tools=[tool], tool_execution="sequential")
    await agent.prompt("加载指南")

    results = [m for m in agent.state.messages if m.role == "tool_result"]
    assert results[0].is_error is False and results[0].content[0].text == "正文内容"
    assert results[1].is_error is False and results[1].content[0].text == "附带规则"
    assert results[2].is_error is True and "超出 skill 目录范围" in results[2].content[0].text
    assert results[3].is_error is True and "超出 skill 目录范围" in results[3].content[0].text
    # disable_model_invocation=True 不能被模型通过 load_skill 读出。
    assert results[4].is_error is True and "not found" in results[4].content[0].text
    assert results[5].is_error is True and "data-guide" in results[5].content[0].text


async def test_read_body_and_resource_size_limit(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path, "big", name="big", description="大小限制测试", body="b" * 200
    )
    (skill_dir / "large.txt").write_text("x" * 200, encoding="utf-8")
    skill = load_skills([tmp_path]).skills[0]

    with pytest.raises(ValueError, match="过大"):
        skill.read_body(max_bytes=50)
    with pytest.raises(ValueError, match="过大"):
        skill.read_resource("large.txt", max_bytes=50)

    tool = build_load_skill_tool([skill], max_bytes=50)

    async def noop(x: object) -> None:
        return None

    body_res = await tool.execute("c1", {"skill_name": "big"}, noop)
    assert body_res.is_error is True and "过大" in body_res.content[0].text

    # allow_resources=False 时，即使直接调用 execute 也必须拒绝读取附带资源。
    no_res_tool = build_load_skill_tool([skill], allow_resources=False)
    denied = await no_res_tool.execute(
        "c2", {"skill_name": "big", "resource_path": "large.txt"}, noop
    )
    assert denied.is_error is True and "不允许读取" in denied.content[0].text


def test_frontmatter_nested_lists_and_inline_comments(tmp_path: Path) -> None:
    skill_dir = tmp_path / "data-guide"
    skill_dir.mkdir()
    content = (
        "\ufeff---\r\n"
        "name: data-guide # 合法短横线名称\r\n"
        "disable-model-invocation: true # 行内注释不能破坏布尔解析\r\n"
        "description: >- # 块标量后带行内注释\r\n"
        "  用于查询场景：支持口径说明\r\n"
        "  ---\r\n"
        "  与字段映射。\r\n"
        "metadata: # 嵌套映射后带行内注释\r\n"
        "  owner: analytics\r\n"
        "  url: https://example.com/a#section\r\n"
        "  tags:\r\n"
        "    - sql\r\n"
        "    - bi\r\n"
        "---\r\n"
        "\r\n"
        "正文第一行\r\n正文第二行\r\n"
    )
    (skill_dir / "SKILL.md").write_bytes(content.encode("utf-8"))
    res = load_skills([tmp_path])
    assert len(res.diagnostics) == 0
    skill = res.skills[0]
    assert skill.name == "data-guide"
    assert skill.disable_model_invocation is True
    assert skill.description == "用于查询场景：支持口径说明 --- 与字段映射。"
    assert skill.metadata["owner"] == "analytics"
    assert skill.metadata["url"] == "https://example.com/a#section"
    assert skill.metadata["tags"] == ["sql", "bi"]
    assert skill.read_body() == "正文第一行\n正文第二行"
