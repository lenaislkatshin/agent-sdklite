# 接口设计

定位与范围边界见 `AGENTS.md`，本文说明 6 个模块的公开接口、组合行为以及与 Pi TS 原版 `packages/coding-agent` 的差异。

## 模块划分

| 模块 | 内容 | 内部依赖 |
|---|---|---|
| `_frontmatter.py` | 零依赖 YAML frontmatter 解析器 | 无 |
| `hooks.py` | `HookSet`、`HookRegistry`、`compose_hooks`、`compose_on_payload` | `agent_looplite` |
| `skills.py` | `Skill`、`load_skills`、`resolve_skill`、`format_skills_for_prompt`、`build_load_skill_tool`、`expand_skill_command` | `_frontmatter`、`agent_looplite` |
| `prompts.py` | `PromptTemplate`、`load_prompt_templates`、`parse_command_args`、`substitute_args`、`expand_prompt_template`、`build_system_prompt` | `_frontmatter` |
| `compact.py` | `truncate_head`、`truncate_tail`、`tool_output_truncation_hook`、`estimate_tokens`、`estimate_context_tokens`、`serialize_conversation`、`find_cut_point`、`summarize_messages`、`apply_compaction_summary` | `agent_looplite` |
| `session.py` | `SessionStore`、`InMemorySessionStore`、`JsonlSessionStore`、`SessionManager`、条目编解码 | `compact`、`agent_looplite` |
| `runtime.py` | `subagent_tool`、`AgentSDK` | `hooks`、`prompts`、`skills`、`agent_looplite` |

依赖严格单向，没有互相导入，运行期只依赖 `agent_looplite` 与 Python 标准库。

## 1. hooks：多钩子组合

`agent_looplite` 的循环配置每个时机只接收单个回调函数。`hooks.py` 提供 `HookSet`、`HookRegistry` 和 `compose_hooks(*items)`，把多组循环钩子合成为单套 `HookSet`（用 `hooks.loop_kwargs()` 直接解包给 `AgentLoopConfig` 或 `Agent`；单独使用 `HookSet(..., tools=...)` 时，`loop_kwargs()` 同样会应用 `tools` 过滤）。

组合规则：

| 钩子 | 组合语义 |
|---|---|
| `before_tool_call` | 按注册顺序执行；支持按 `tools`（工具名集合或谓词，拒绝裸字符串）过滤；首个返回 `BeforeToolCallResult(block=True, ...)` 立即短路，不再调用后续钩子 |
| `after_tool_call` | 按注册顺序链式执行；支持按 `tools` 过滤；每个钩子拿到上一钩子合并后的 `AgentToolResult`，未填字段保持原值（`details` 用 `UNSET` 区分） |
| `transform_context` | 按顺序链式执行，前一个的输出转成元组传给下一个 |
| `convert_to_llm` | 按顺序链式执行；没有注册时合成结果为 `None`，交回 `agent_looplite` 默认滤除 `CustomMessage` |
| `finish_turn` | 全部执行；最终决策中 `"end"` 优先于 `"continue"` |

连接器层的 `on_payload` 属于 `ChatCompletionsClient` 而非循环配置，独立提供 `compose_on_payload(*hooks)` 串联后直接传给 `ChatCompletionsClient(on_payload=...)`。

钩子抛出异常不吞掉，与 `agent_looplite` 的故障语义一致。

## 2. skills：Skills 加载与渐进披露

对齐 Pi `skills.ts` 与 Agent Skills 规范，**必须由调用方显式传入目录或 Markdown 文件路径**，不隐式扫描宿主机全局目录。

- `load_skills(paths) -> LoadSkillsResult` 按传入顺序加载目录和显式指定的 Markdown 文件。
  - 递归扫描时按子目录名排序，跟随目录软链接并用真实路径防循环，跳过隐藏目录及 `node_modules`、`__pycache__`。找到 `SKILL.md` 后停止扫描其子目录。
  - 缺少 `name` 时，`SKILL.md` 使用父目录名，其他 Markdown 文件使用去掉后缀的文件名。`name` 最长 64 字符，只允许小写字母、数字和连字符，连字符不能出现在首尾或连续出现。`SKILL.md` 的 `name` 还须与父目录名一致。违反这些规则时保留条目并记录 `warning`。
  - `description` 超过 1024 字符时保留并告警，缺少时跳过并告警。软链接指向同一已加载文件时静默去重。不同文件重名时先加载者胜出，并记录 `collision`。
- `resolve_skill(skills, name)`：按名称精确查找。
- `format_skills_for_prompt(skills, *, tool_name="load_skill", include_location=False)`：跳过 `disable_model_invocation=True` 的条目，输出带 XML 转义的 `<available_skills>` 列表。
- `build_load_skill_tool(skills, *, name="load_skill", allow_resources=True, max_bytes=256*1024)`：生成 `AgentTool`，自动过滤 `disable_model_invocation=True` 的条目，支持按名读取正文和 skill 目录内的相对路径资源；严格校验 `resolve().is_relative_to(base_dir.resolve())` 防路径穿越和软链接逃逸，并对正文和附带资源统一执行 `max_bytes` 字节上限。
- `expand_skill_command(text, skills, *, include_location=False)`：展开 `/skill:<name> [args]`，即使 `disable_model_invocation=True` 也能显式展开；默认不输出宿主机路径 `location`。

## 3. prompts：提示词模板与系统提示拼装

参数解析与替换对齐 Pi `prompt-templates.ts`：

- `load_prompt_templates(paths) -> LoadPromptsResult`：加载显式指定的 `.md` 文件，或扫描显式指定目录下一层的非隐藏 `.md` 文件。软链接静默去重，显式指定的非 `.md` 文件记诊断。模板名取文件名去 `.md` 后缀。缺少 `description` 时取正文首个非空行的前 60 字符，超出时追加 `...`。
- `parse_command_args(args_string)`：类 shell 切分，支持单双引号与空引号。
- `substitute_args(content, args)`：单趟替换 `$1`、`$2`、`$@`、`$ARGUMENTS`、`${N:-default}`、`${@:-default}`、`${ARGUMENTS:-default}`、`${@:N}`、`${@:N:L}`；参数值内容不被二次替换。
- `expand_prompt_template(text, templates)`：展开 `/<name> [args]`（去除首尾空白后匹配，命令名不含 `:` 以免与 `/skill:<name>` 冲突），未知命令原样返回。
- `build_system_prompt(static_sections=..., skills_section=..., dynamic_sections=...)`：固定静态段与稳定技能段在前，动态尾部段在后，便于命中模型前缀缓存。

## 4. compact：输出截断与摘要压缩

对齐 Pi `tools/truncate.ts` 与 `compaction/`：

1. **工具大输出截断**：
   - `truncate_head(content, *, max_lines=2000, max_bytes=50*1024)`：保留开头完整行，首行超字节上限时返回空并置 `first_line_exceeds_limit=True`。
   - `truncate_tail(content, *, max_lines=2000, max_bytes=50*1024)`：保留末尾完整行，末行单独超字节上限时按合法 UTF-8 字符边界截取末尾并置 `last_line_partial=True`。
   - `tool_output_truncation_hook(...)`：生成 `after_tool_call` 钩子，支持按 `tail_tools` 为命令输出类工具切到尾截断，保留原 `details`。
2. **体量与 Token 估算**：
   - `message_chars(message)`：计入正文、`ThinkingContent` 与 `ToolCall` 参数。
   - `estimate_tokens(message)`：按 `ceil(chars / 4)` 保守估算。
   - `estimate_context_tokens(messages, *, valid_usage_from=0)`：优先取下标 `>= valid_usage_from` 的最后一条有效助手回复 `usage`，叠加其后新增消息的估算；压缩后传入新区间起点可避免误用压缩前旧 `usage`。
3. **显式 LLM 摘要压缩**：
   - `serialize_conversation(messages)`：将对话序列化为带角色标签的文本，省略思考内容，避免摘要模型续写对话。
   - `find_cut_point(messages, *, keep_recent_tokens=20000)`：从后往前找合法原子块切分点，不拆开 `AssistantMessage(tool_calls)` 与对应 `ToolResultMessage`。
   - `summarize_messages(messages, *, model, ...)`：调用任意 `ModelClient` 生成摘要（支持 `previous_summary` 增量更新），拒绝 `stop_reason == "length"` 的截断摘要和含工具调用的异常响应。
   - 配合 `apply_compaction_summary()` 在内存替换历史，或通过 `SessionManager.compact()` 在回合间隙落盘。

## 5. session：轻量树状会话存储

对齐 Pi `session-manager.ts` 的树状结构与上下文重建语义：

- 条目类型：`SessionHeader`、`MessageEntry`、`CompactionEntry`、`CustomEntry`。消息复用 `agent_looplite.encode_messages` / `decode_messages`，与 `agent_looplite` 的消息版本兼容。
- 异步存储协议 `SessionStore`：`load`、`create`、`append`、`list_ids`、`delete`。内置 `InMemorySessionStore` 与 `JsonlSessionStore`（`session_id` 做字符集与路径安全校验；按 `\n` 切分记录，兼容正文中的 `U+2028`/`U+2029`；`create` 使用排他 `"x"` 模式原子创建）。接入 PostgreSQL / Redis 等数据库时实现 `SessionStore` 即可。
- `SessionManager`：提供 `open()`、`append_message()`、`append_messages()`、`append_compaction()`（校验 `first_kept_entry_id` 位于当前分支且不落在孤儿 `ToolResultMessage` 边界上）、`append_custom()`、`branch(entry_id)`、`get_branch()`、`fork(new_session_id)`、`build_context()`、`estimate_context_tokens()`（仅信任最新压缩快照之后的 `usage`）与 `compact(model=...)`（自动衔接上一次摘要与 `first_kept_entry_id`）。
- `build_context()` 遇到分支上最后一条 `CompactionEntry` 时，保留开头连续系统消息、插入摘要消息，拼接快照之前自 `first_kept_entry_id` 起的保留消息，并无条件保留快照之后追加的全部新消息。

## 6. runtime：子 Agent 与 AgentSDK

- `subagent_tool(...)`：把独立 `agent_loop` 包装成父 agent 的 `AgentTool`，通过 `on_update` 透传子工具进度，父任务取消时同步取消子循环并等待收尾；严格按最后一条助手消息判定结果（不拼接也不回退到前序过渡话），触达轮次/工具/时长上限、被中止或末条回复因 `length` 截断时均返回 `is_error=True` 并在正文写明原因与部分输出。
- `AgentSDK`：组合 `model`、`system_prompt`、`static_sections`、`dynamic_sections`、`tools`、`skills`、`templates`、`hooks`、`tool_execution` 与 `limits`，提供 `composed_hooks()`、`effective_system_prompt()`、`effective_tools()`、`expand_input()`、`build_config()`、`build_context()`、`create_agent()`。不修改传入的 `model` 实例；仅当存在模型可见 skill 且 `tools`/`extra_tools` 未提供同名工具时自动挂载 `load_skill`；若传入历史已以 `SystemMessage` 开头，与 `agent_looplite.Agent` 一致沿用既有系统消息。

## 与 Pi 的差异

| 地方 | Pi `packages/coding-agent` | 本库 `agent-sdklite` | 原因 |
|---|---|---|---|
| 依赖与解析器 | 依赖 `yaml`、`ignore` 等 npm 包 | 仅依赖 `agent-looplite` 与标准库 | 保持离线部署轻量，避免拖入额外依赖 |
| 钩子与扩展模型 | 事件总线式 `ExtensionRunner`，支持外部脚本热加载与错误吞咽回调 | 组合 5 个 `agent_looplite` 回调（`finish_turn` 规则参考 `pi-python`）及独立 `compose_on_payload`，异常照常抛出 | 对齐 `agent_looplite` 故障语义，不做不受信代码动态加载 |
| Skills 发现与路径 | 扫描全局/项目目录，读 `.gitignore`，加载根目录直接 `.md`；`<available_skills>` 与 `/skill:` 默认含绝对路径 `<location>` | 必须显式传路径，跳过隐藏与构建目录，目录内只扫 `SKILL.md`（并校验目录名一致）；提供防越界 `load_skill` 工具，默认不暴露 `<location>` | 服务端 SDK 不应隐式读宿主机全局配置或向模型暴露宿主机路径，且本库不内置通用文件读取工具 |
| Prompts 展开与系统提示 | `/<name>` 允许含 `:` 且不剥离前导空白；`system-prompt.ts` 使用结构化 XML sections 与 diff patch | 命令名排除 `:` 以避让 `/skill:`，匹配前 `.strip()`；`build_system_prompt` 为三段式纯文本拼装 | 避免与 `/skill:` 冲突，保持系统提示拼装简单且前缀缓存友好 |
| 上下文压缩 | 含 `split-turn` 双摘要与编码文件操作追踪；`truncateTail` 在 `maxLines=1` 且单行超字节时误标 `lines` | 省略编码文件追踪与 `split-turn`；`truncate_tail` 正确标 `bytes` | 本库不绑定本地编码工具，保持摘要压缩简单可控 |
| 会话存储 | 同步文件 I/O，含 `model_change`、`thinking_level_change`、`context_edit`、分支摘要与损坏行跳过修复 | 异步 `SessionStore` 协议，保留消息、压缩与自定义条目；损坏 JSON 显式报错 | 适配异步存储后端，避免静默掩盖数据损坏 |
| 子 Agent 与运行外壳 | `AgentSession` + 子进程式 `examples/extensions/subagent`、TUI / CLI / 内置编码工具 / MCP | 进程内 `subagent_tool` 与薄装配器 `AgentSDK`，不含 TUI / CLI / 本地执行工具 / MCP | 保持轻量 SDK 边界，不引入应用外壳与本地执行安全假设 |
