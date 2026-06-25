# Agent 项目面试拆解：差旅出行助手

> 按 `LLM_Project_Interview_Framework.md` 的 Agent 方法论逐条分析。项目路径：`D:\code_list\some tricks\Agent`

---

## 项目速览

| 维度 | 数据 |
|------|------|
| 名称 | 差旅出行助手 — 多智能体旅行规划系统 |
| 代码量 | 2071 行 Python |
| Agent 数 | 8 个 |
| Tool 数 | 7 个（分布在 5 个 MCP 式 Server） |
| 依赖 | `anthropic` + `python-dotenv` + `httpx` + `ddgs`（可选） |
| 模型 | DeepSeek v4-flash（可切换任意 Anthropic 兼容端点） |
| 核心亮点 | AgentScope → 原生 Anthropic SDK 重构，代码减少 76%，依赖 3→1 SDK |

---

## 一、构建阶段：Agent 怎么设计出来的

### 1. 任务是什么，为什么需要 Agent

**任务**：用户用自然语言描述差旅需求（如"下周五去北京出差三天"），系统自动完成意图识别、事件提取、天气查询、住宿标准查询、偏好匹配、行程规划、结果汇总。

**为什么不能一次 LLM 调用解决？**
- 链路长：需要先解析意图 → 提取事件要素 → 查询天气/住宿/偏好 → 综合规划 → 汇总输出
- 中间依赖：天气查询和行程规划都依赖事件收集的结果；行程规划依赖天气+住宿+偏好三个并行查询的结果
- 需要动态决策：用户说"下周五"需要推算具体日期；说"那边"需要从历史记忆消歧

**为什么适合用 Agent？**
- 任务流程不固定：不同用户输入触发的子任务组合不同（有的要查天气、有的不要）
- 需要外部工具：天气 API、网页搜索、知识库检索、记忆读写
- 需要多步协调：子任务之间有依赖关系，需要调度编排

> **简历表述**：针对差旅规划流程中意图识别、信息查询、行程编排依赖人工逐项操作的问题，设计了一个基于 LLM 的多智能体旅行规划系统，实现从自然语言需求到完整行程方案的自动生成。

---

### 2. Agent 架构怎么设计

**架构选型**：**半结构化多 Agent + 依赖图并行调度**。

```
调度层: main_loop
  ├─ 扫描 pending task → can_start() 检查依赖
  ├─ 所有就绪 task → asyncio.gather 并行执行
  └─ 全部完成 → 返回"结果汇总"输出

执行层: 8 个独立 Agent
  ├─ intent_agent      → 意图分析 + 动态创建子任务（唯一有权建 task 的 Agent）
  ├─ event_agent       → 提取行程要素（出发地/目的地/日期/目的）
  ├─ info_agent        → 天气查询 + 网页搜索
  ├─ rag_agent         → 差旅政策知识库检索
  ├─ preference_agent  → 偏好识别与持久化
  ├─ memory_agent      → 历史记录查询（只读）
  ├─ itinerary_agent   → 综合规划生成完整行程
  └─ summarizer_agent  → 结果汇总为自然语言（无 tool）
```

**为什么不是完全开放式单 Agent？**
- 可控性：8 个 Agent 各司其职，职责边界清晰，出问题时能快速定位
- 并行度：天气查询和偏好查询互不依赖，天然可以并行——单 Agent 串行执行会浪费延迟
- 可观测：每个 task 独立 JSON 状态文件，调度过程完全透明

**为什么不用固定工作流？**
- 用户输入不可预测：有的要查天气、有的不要；有的要改偏好、有的直接规划
- 由 LLM（intent_agent）动态决定创建哪些子任务，灵活匹配不同需求

> **简历表述**：系统采用两层多智能体架构——调度层通过扫描 task 状态文件的依赖图自动发现最大并行度，执行层由 8 个独立 Agent 组成，每个 Agent 为纯函数 `run(client, task_context) → str`，无类继承、无框架黑盒。

**面试核心回答**（可直接用）：
> "Agent 系统的核心矛盾是灵活性和可控性。完全固定流程稳定但泛化弱，完全开放 Agent 灵活但不可控。所以我采用了半结构化方案：由 intent_agent（LLM）动态决定任务图结构，由 main_loop（代码）保证调度确定性。LLM 负责'该做什么'，代码负责'怎么执行'。"

---

### 3. 模型怎么选

| 环节 | 模型 | 原因 |
|------|------|------|
| 全部 Agent | DeepSeek v4-flash | 性价比高，支持 Anthropic 兼容端点 |
| 向量检索 | BGE 中文模型 | 轻量、中文语义匹配好 |
| 备选 | 任意 Anthropic 兼容端点 | 通过 `.env` 切换，支持 Kimi/GLM/MiniMax |

**Anthropic 兼容端点的设计**：
```
DeepSeek API → 兼容 Anthropic Messages API 格式
  → 用 Anthropic SDK 调用 → 底层实际走 DeepSeek 模型
```

这意味着模型选择是**可插拔的**——换模型只需改 `.env` 里的 `MODEL_ID` 和 `ANTHROPIC_BASE_URL`。

**为什么没有分层使用不同模型？**
- ~2000 行代码的项目规模下，引入多模型增加复杂度 > 带来的收益
- 但设计上预留了分层空间（每个 Agent 的 `MODEL` 是独立常量，可逐 Agent 覆盖）

---

### 3.5 原生 SDK vs 框架：为什么不用 LangChain / LangGraph

> 此项目是原生 Anthropic SDK 实现，没有使用任何 Agent 框架。**这是面试中的核心差异化加分点。**

**与主流框架的对照：**

| 维度 | 本项目（原生 SDK） | LangChain Deep Agents | LangGraph |
|------|--------------------|---------------------|-----------|
| Agent 循环 | 手写 `while has_tool_use:` | AgentExecutor 内部调度 | 图节点路由 |
| Tool 系统 | MCP 式 Server + `assemble_for_agent()` | `@tool` 装饰器 → provider schema | 同 LangChain tool |
| 任务调度 | 手写 `main_loop` + `can_start()` 依赖图 | 靠 SubAgentMiddleware 的 `task` tool | 图 runtime 状态流转 |
| 上下文传递 | 三条路径，选择性注入 | Memory middleware 全局策略 | 图节点间 state 自动传递 |
| 停止控制 | 三层兜底：代码硬上限 + Prompt 规则 + 意图速查表 | `recursion_limit` + stopping condition | `recursion_limit` + 条件路由 |
| 出错排查 | messages 数组全透明 | 需理解 middleware 执行顺序 | checkpoint 回放 |
| 依赖量 | 1 个 SDK | LangChain + LangGraph + deepagents | LangGraph + LangChain |

**三个具体对比点（面试可直接用）：**

**① 停止控制：`recursion_limit` 和你三层兜底的区别**

Deep Agents 的 `recursion_limit`（默认 1000）是机械上限——超限就停。你的 intent_agent 需要的不只是"别超过 10 次"而是"意图分析完成后必须输出文本"——这是语义层面的停止条件。框架无法表达"六种意图类型各自最少需要哪些子任务"这种业务规则，你只能在 Prompt 里手写速查表 + 停手规则，再由代码的 `MAX_TOOL_ITERATIONS` 兜底。

**② 上下文注入：框架替你做了你不想要的决策**

LangChain 的 ConversationBufferMemory 对所有消息一视同仁。你的设计是"intent/summarizer 注入会话历史，中间 Agent 只拿上游输出"——选择性注入。框架的全局 Memory 策略要改成你的行为，需要在多个 middleware 之间调整配置甚至 fork，而你只是在 `run_one()` 里加了一个 `if task.subject in (...)`。

**③ 复杂度取舍：~2000 行的项目不值得引入 LangGraph**

LangGraph 的核心价值——checkpointing、持久化、多 graph 协作、流式中间态——在 ~2000 行规模的项目里是过度设计。你的 `main_loop` 调度器 150 行、`task_system` 150 行、`session_context` 70 行，三者加起来不到 400 行就完成了 LangGraph 的核心功能。当项目增长到需要跨会话持久化、多 Agent graph 嵌套、人类审批中断时，LangGraph 的开销才值得。

**面试回答模板：**

> "我调研了 LangChain 的 Deep Agents。它的 middleware 栈和我的项目在能力层面是对齐的——SubAgentMiddleware 对应我的 intent_agent + create_task，FilesystemMiddleware 对应我的 tool server 模式，Summarization 对应我的 SessionContext。但我选择原生 SDK 是因为：第一，精细控制需求——intent_agent 的停手逻辑需要代码/Prompt/业务三层兜底，框架的 stopping condition 无法表达'六种意图各需多少子任务'的业务语义。第二，规模权衡——~2000 行的项目，手写调度器 150 行就搞定了，引入 LangGraph 整套图运行时的复杂度远大于收益。"

---

### 4. 工具怎么设计

**5 个 MCP 式 Tool Server，7 个 tool：**

| Server | Tool | 功能 |
|--------|------|------|
| `task_server` | `create_task` | 动态创建子任务（仅 intent_agent 可调） |
| `memory_server` | `read_memory` / `save_preference` / `save_trip` | .md 记忆的读写 |
| `weather_server` | `get_weather` | 调用 wttr.in 免费天气 API |
| `search_server` | `web_search` | DuckDuckGo 网页搜索 |
| `knowledge_server` | `search_knowledge` | Milvus 向量检索差旅政策 |

**工具设计的关键决策**：

**① MCP 式独立注册，按需组装**

```python
# 每个 Agent 声明自己需要哪些 server
REQUIRED_SERVERS = ["task_server", "memory_server"]

# 框架在运行时自动组装
tools, handlers = assemble_for_agent(REQUIRED_SERVERS)
```

新增 tool 只需新建一个 server 文件，**不用改任何 Agent 代码**。

**② Tool 从 Agent 身上剥离**

旧框架中 tool 定义散落在 Agent 类内部，改一个 tool 要改多个 Agent。重构后每个 Tool Server 独立一个文件，导出 `TOOL_DEFS` + `HANDLERS`。

**③ 参数校验和异常处理**

Tool handler 是纯异步函数，调用前框架层校验参数完整性，调用后统一处理异常并封装为结构化 Observation 返回给 LLM。

> **简历表述**：实现 MCP 式 Tool Server 系统——7 个 tool 按 Agent 声明的 `REQUIRED_SERVERS` 自动组装，tool 从 Agent 代码中剥离为独立 Server 文件，新增 tool 零改动 Agent 代码。

---

### 5. Prompt 怎么设计

**静态 + 动态分离**：

| 层 | 内容 | 存放位置 |
|----|------|---------|
| 静态 SYSTEM_PROMPT | Agent 的角色、职责、工具使用规则 | 每个 Agent 文件的 `SYSTEM_PROMPT` 常量 |
| 静态 Tool 声明 | Anthropic tool schema | 每个 Server 的 `TOOL_DEFS` |
| 动态 task_context | 当前任务描述 + 前序 Agent 输出 | `main_loop` 运行时从磁盘读取并注入 |
| 动态 session_history | 多轮对话上下文 | `SessionContext.format_for_agent()` 按需格式化 |

**Prompt 调优过程中的关键改动**（来自 BUG_FIXES.md）：

| 问题 | 改了什么 | 为什么 |
|------|---------|--------|
| intent_agent 无限创建任务 | 新增"停手规则"——建完任务后必须输出文本，禁止再调工具 | LLM 不知道何时该停止 tool-use 循环 |
| 意图类型模糊 | 10 条散乱规则 → 一张速查表（意图类型 ↔ 最少需要哪些子任务） | 结构化约束比自由文本更可靠 |
| 任务图不完整 | 增加 `validate_and_repair()` 后验校验 | LLM 可能忘记创建"结果汇总"或写错依赖关系 |

**设计文档**：《提示词管理方案.md》进一步规划了统一的 `assemble_system_prompt()` 入口，消除当前 8 个 Agent 各自管理 SYSTEM_PROMPT 的分散问题。

---

### 6. 记忆模块怎么做

**双层 .md 记忆系统**：

```
memory/default/
├── home-location.md     # type: preference — "常驻地：天津"
├── hotel-preference.md  # type: preference — "偏好酒店：汉庭"
├── trip-20260601.md     # type: trip       — 历史行程记录
└── ...
```

| 维度 | 设计 |
|------|------|
| 格式 | `.md` + YAML frontmatter（`name` / `description` / `type`） |
| 分类 | `preference`（偏好，跨会话持久化）/ `trip`（行程，历史记录）/ `fact` / `reference` |
| 读写方式 | Agent 通过 `read_memory` / `save_preference` / `save_trip` tool 按需拉取 |
| 与旧方案的核心差异 | 旧方案：CLI 每轮读全量 JSON → LLM 总结 → 全量注入 system prompt（Push）；新方案：Agent 自己决定要不要查、查什么（Pull） |

**核心原则**：记忆不是越多越好，而是要**可检索、可分类、可更新、可遗忘**。

> **简历表述**：构建双层 .md 记忆系统（frontmatter 元信息 + Markdown 正文），分离偏好与行程写入路径。Agent 通过 tool 按需拉取替代 JSON 全量注入，LLM 推理时自主判断是否需要查记忆、查哪部分。

---

### 7. 上下文怎么传递

上下文在 Agent 之间有三条传递路径，分别对应三种生命周期：

```
┌─────────────────────────────────────────────────────────────┐
│                     上下文传递三条路径                        │
├──────────────┬──────────────────┬───────────────────────────┤
│   路径       │   存储介质        │   生命周期                 │
├──────────────┼──────────────────┼───────────────────────────┤
│ task 间传递  │ JSON 文件（磁盘） │ 单次 main_loop 内的任务链  │
│ 轮次间传递   │ SessionContext   │ 同一会话的多轮对话间       │
│ 长期记忆     │ .md 文件（磁盘） │ 跨会话持久化               │
└──────────────┴──────────────────┴───────────────────────────┘
```

**① task 间传递：`task_context` + 磁盘 JSON**

这是最主要的上下文通道。`main_loop` 在调度每个 task 时：

```python
# main.py: run_one()
previous = _collect_previous_results(task.blockedBy)  # 从磁盘读依赖 task 的 output
task_context = {
    "id": task.id,
    "subject": task.subject,
    "description": task.description,       # 任务描述（由 intent_agent 创建时写入）
    "previous_results": previous,          # 所有前序 task 的输出列表
}
```

`_collect_previous_results()` 从 `data/tasks/task_*.json` 读取所有 `blockedBy` 依赖任务的 `output` 字段，组装为 `[{agent, output}, ...]` 列表。Agent 的 `run()` 收到 `task_context` 后将其注入 LLM 的 system prompt 或 user message。

**关键设计**：依赖图本身就定义了上下文流向——`行程规划` blockedBy `[天气查询, 住宿标准, 偏好查询]` → 它自动拿到这三者的输出。

**② 轮次间传递：`SessionContext`**

多轮对话场景下，用户追问"那后天那边天气怎么样？"，需要知道"那边"指上轮的北京、"后天"基于上轮日期推算。

```python
# harness/session_context.py
class SessionContext:
    turns: list[Turn]         # 最近 N 轮对话（max_turns=3）
    
    def start_turn(user_input)    # 开始新轮
    def record_agent_output(...)  # 记录 agent 的 output
    def finish_turn(final_response)
    def format_for_agent(subject) # 格式化为 agent 可读文本
```

**只注入 intent_agent 和 summarizer_agent**：

```python
# main.py: run_one()
if session and task.subject in ("意图分析", "结果汇总"):
    task_context["session_history"] = session.format_for_agent(task.subject)
```

其他 Agent 不需要会话历史——它们只需要当前 task 的依赖输出。这样避免了无关上下文污染。

**压缩策略**：
- 每轮只保留 agent 输出的前 500 字符（`output[:500]`）
- 最多保留 3 轮（`max_turns=3`）
- 超过后自动弹出旧轮次

**③ 长期记忆：`.md` + tool 按需拉取（Pull）**

区别于前两条的 Push 模式，记忆系统是 Pull 模式——Agent 在推理时自己决定要不要查记忆、查什么：

```
Agent 需要消歧"上次那家酒店" 
  → LLM 推理：我不知道"上次那家"指什么
  → 调 read_memory tool（type=trip）
  → memory_server 扫描 memory/*.md 文件
  → 返回匹配的行程记录
  → LLM 消歧：汉庭 → 写入 task_context 供后续使用
```

**三种上下文的协作关系**：

```
用户: "下周五去北京出差三天"
  │
  ▼
intent_agent
  ├─ task_context.description = 用户原话
  ├─ task_context.session_history = 前轮对话（如有）
  ├─ LLM 调 read_memory → 查到常驻地=天津（长期记忆）
  └─ 创建子任务，各 task.description 写入具体指令
        │
        ▼
event_agent
  └─ task_context.description = "提取事件要素"
      task_context.previous_results = []（无依赖）
        │
        ▼
itinerary_agent
  └─ task_context.description = "规划行程"
      task_context.previous_results = [
          {agent: "事件收集", output: "出发地=天津, 目的地=北京, ..."},
          {agent: "天气查询", output: "北京 小雨 15°C"},
          {agent: "住宿标准", output: "400元/晚"},
          {agent: "偏好查询", output: "汉庭"},
      ]
```

> **简历表述**：上下文传递三条路径——task 间通过 JSON 持久化依赖链自动注入前序输出，轮次间通过 SessionContext 维护最近 N 轮对话摘要（500 字符截断），长期记忆通过 .md 文件 + tool 按需拉取。只给需要会话历史的 Agent（intent/summarizer）注入轮次上下文，避免无关信息污染。

---

### 8. 上下文压缩：长链路下的上下文预算控制

第 7 节讲了"上下文怎么传"，本节讲"上下文过长时怎么压"。当前项目已有雏形，但仍在演进中。

**三种上下文的压缩策略现状：**

| 上下文类型 | 当前策略 | 压缩方式 | 待改进 |
|-----------|---------|---------|--------|
| 轮次间（SessionContext） | 最近 3 轮，每轮 agent 输出截前 500 字符 | 固定窗口 + 字符截断 | ✅ 已到位 |
| task 间（previous_results） | `_collect_previous_results()` 全量读取依赖 task output | **无截断保护** | ❌ 后续应引入字段筛选或 2K 预算 |
| 长期记忆（.md files） | Agent 通过 tool 按需拉取 | Pull 模式，根本不需要压缩 | ✅ 设计层面已解决 |
| tool result | handler 内部做结构化处理 | 只返回关键字段 | ⚠️ 无统一预算机制 |

**设计原则——选择性注入而非全量拼接：**

不是所有 Agent 拿到一样的上下文。当前项目已经在践行这个原则：

```
intent_agent     → session_history + task_description（需要全局视野）
summarizer_agent → session_history + all previous_results（需要汇总）
中间执行 Agent   → 只拿自己的 task_description + 自己依赖的 previous_results
memory_agent     → 不需要 session_history，只需要 read_memory tool
```

**已有规划（来自《上下文压缩方案.md》）：**

参考 Anthropic learn-claude-code s20 的压缩体系，后续引入：

| 压缩层 | 触发条件 | 动作 |
|--------|---------|------|
| tool_result 预算 | 单条 tool 返回 > 阈值 | 磁盘固化 + 预览注入 |
| previous_results 截断 | 前序输出累积 > 2K 字符 | 只保留结构化摘要字段 |
| LLM 摘要 | 上下文窗口逼近上限 | LLM 生成结构化摘要，原始全文保留在文件系统 |

> **简历/面试表述**：上下文不是无脑拼接，而是按生命周期和 Agent 职责分配预算——轮次间 3 轮 × 500 字符摘要，task 间按依赖链自动注入前序输出，长期记忆 Pull 模式按需拉取。只给入口和汇总 Agent 注入会话历史，中间 Agent 只看自己需要的信息。后续引入 token budget 和 LLM 摘要压缩，对 tool result 和 previous results 做分层截断。

---

### 9. 错误恢复与降级：五层故障恢复体系

当前项目已实现的错误处理分散在多个模块中，按五层框架重新组织：

**① Tool 层：参数校验 + 退避重试**

- `harness/error_recovery.py`：`with_retry()` 包装 LLM 调用，429/529 自动退避重试
- tool handler 内做参数校验：如 `CHECK_ARGS` 字典为每个 tool 定义参数合法性检查
- 搜索无结果 → 返回空列表而非报错，让 LLM 自行判断是否需要改写 query

**② Agent 层：tool-use 循环上限**

- intent_agent 的 tool-use 循环硬上限 `MAX_TOOL_ITERATIONS = 10`
- System Prompt 中的"停手规则"：建完任务后必须输出文本

**③ 任务图层：`validate_and_repair()` 后验校验**

- 自动检查任务图完整性：结果汇总是否存在、blockedBy 引用是否有效、结果汇总是否依赖所有业务任务
- 自动修复：补充缺失的结果汇总、修正无效依赖、为空业务集创建兜底任务
- 死锁检测：pending 非空但 ready 为空 → 打印死锁信息并退出

**④ 模型层：主备切换 + 熔断**

```python
# harness/error_recovery.py
configure_recovery({
    "primary": "deepseek-chat",      # 主模型
    "fallback": "FALLBACK_MODEL_ID"  # 备选模型
})
```

- 主模型连续失败 → 自动切换到备选
- 熔断机制注释已预留（待实现）

**⑤ 用户交互层：部分结果 + 失败原因**

- 即使某 task 失败，`asyncio.gather(return_exceptions=True)` 不阻断其他 task
- 最终输出即使没有"结果汇总"也会返回最后一个完成的 task 的 output
- 追问场景降级：简单追问只建增量 task（如单查天气），不重建完整任务图

**五层恢复体系总览：**

```
Tool 层失败   → 重试 → 换工具 → 返回结构化错误
Agent 层失败  → 硬上限截断 → 简化 prompt → 降低复杂度
任务图层异常  → validate_and_repair() 自动修复 → 终止并说明原因
模型层不可用  → 退避重试 → 切换备选模型 → 熔断
用户层兜底    → 返回部分结果 + 失败原因 + 可操作建议
```

**核心设计原则（已在项目中落地）：**

1. **局部重试优于全局重跑**：一个 tool 超时不会让已完成的其他 tool 白做
2. **逐级升级而非一步到底**：先重试 → 再换策略 → 最后降级/终止
3. **LLM 生成的不可靠输出必须有代码兜底**：`validate_and_repair()` 在调度前自动修复残缺任务图
4. **失败要可解释**：每层失败都有明确的日志和修复记录（`[repair]` / `[deadlock]` / `[fail]`）

> **简历/面试表述**：错误恢复不是简单 try-catch，而是五层分级的故障恢复体系——Tool 层参数校验与退避重试、Agent 层硬上限截断与局部重试、任务图层后验校验自动修复 LLM 生成的残缺依赖图、模型层主备切换与熔断、用户层返回部分结果与失败原因。关键原则是局部重试优于全局重跑、逐级升级而非一步到底、LLM 不可靠输出代码兜底。

---

### 10. 状态管理和流程控制怎么做

**Durable Task System**（JSON 文件持久化）：

```python
@dataclass
class Task:
    id: str              # 唯一 ID
    subject: str         # 任务名（中文）
    description: str     # 任务描述
    status: str          # pending | in_progress | completed | failed
    blockedBy: list[str] # 依赖的任务 ID
    output: str          # 执行结果
```

**流程控制规则**：

| 规则 | 实现 |
|------|------|
| 依赖检查 | `can_start(id)` → 检查所有 blockedBy 是否都 completed |
| 并行执行 | 所有 can_start 的 task → `asyncio.gather` 一把并行 |
| 任务图修复 | `validate_and_repair()` → 自动修复缺失的"结果汇总"、无效依赖、业务任务为空 |
| 死锁检测 | pending 非空但 ready 为空 → 打印 deadlock 信息并退出 |
| 最大迭代 | intent_agent 的 tool-use 循环硬上限 10 次 |
| 模型降级 | 主模型连续失败 → 自动切换到备选模型 |

**后验校验 `validate_and_repair()` 是亮点**：在 intent_agent（LLM）创建完任务图之后、调度开始之前，由代码自动检查和修复任务图的结构完整性。这是"LLM负责决策 + 代码负责保底"的典型实践。

> **简历表述**：引入基于状态机的执行控制——Task 以 JSON 文件持久化，`can_start()` 自动检查依赖，`asyncio.gather` 并行执行就绪任务，`validate_and_repair()` 后验校验修复 LLM 生成的残缺任务图，避免死循环。

---

### 11. 安全和边界怎么做

当前阶段侧重**流程安全**而非权限安全（项目定位为个人助手）：

| 维度 | 措施 |
|------|------|
| 工具调用 | 仅 intent_agent 有权调用 `create_task`（架构级约束） |
| 记忆写入 | 区分 `save_preference`（覆盖式）和 `save_trip`（追加式），防止偏好数据被行程数据污染 |
| 任务图 | `validate_and_repair()` 后验修复，防止残缺任务图导致调度异常 |
| 循环防护 | tool-use 循环硬上限 10 次 + System Prompt 中的"停手规则" |
| 错误恢复 | 429/529 自动退避重试 + 模型降级 + 熔断机制 |

> **提升方向**（面试中可主动提）：如果扩展到多用户场景，需要增加工具白名单、敏感操作二次确认、外部输入指令隔离、全链路日志审计。

---

## 二、运行阶段：一次任务怎么跑完

### 输入 → 规划 → 校验 → 执行 → 观察 → 输出

以"下周五去北京出差三天"为例：

```
你: 下周五去北京出差三天
      │
      ▼
① 输入解析
  main_loop 创建第一个 task："意图分析"，描述=用户原话
      │
      ▼
② 规划（intent_agent）
  LLM 分析输入 → 意图=itinerary_planning，目的地=北京，日期需推算，出发地未知
  → 调 read_memory 查常驻地 → 天津
  → 调 create_task("事件收集") blockedBy=[]
  → 调 create_task("天气查询") blockedBy=["事件收集"]
  → 调 create_task("住宿标准") blockedBy=["事件收集"]
  → 调 create_task("偏好查询") blockedBy=["事件收集"]
  → 调 create_task("行程规划") blockedBy=["事件收集","天气查询","住宿标准","偏好查询"]
  → 调 create_task("结果汇总") blockedBy=["行程规划"]
  → 输出文本："已创建6个任务"
      │
      ▼
③ 校验（建完立刻校验，不是等执行完）
  validate_and_repair() 后验校验任务图完整性
  通过 → 打印任务依赖图（各 task 的 blockedBy）
  不通过 → 自动修复（补"结果汇总"、修无效依赖、补遗漏的业务依赖）
      │
      ▼
④ 执行：main_loop 并行调度
  Round 1: "事件收集" can_start → 执行
  Round 2: "天气查询"+"住宿标准"+"偏好查询" 三个并行执行
  Round 3: "行程规划" can_start → 执行（拿到前三者的 output）
  Round 4: "结果汇总" can_start → 执行
      │
      ▼
⑤ 观察
  每个 task 完成后 output 写入 JSON 文件，后续 task 通过 _collect_previous_results() 读取
  task 执行时调用 weather/search/knowledge tool，结果经 handler 处理后返回给 LLM
      │
      ▼
⑥ 输出
  summarizer_agent 汇总所有前序结果 → 自然语言行程方案
  支持追问："那后天那边天气怎么样？" → session_context 消歧 → 增量任务链
```

**追问场景是怎么处理的？**

用户追问时，intent_agent 会收到 `session_history`（前轮对话摘要 + Agent 输出），据此判断：
- "那边"指上轮的目的地"北京"
- "后天"基于上轮日期推算
- 追问不需要重新建全部子任务 → 只建"天气查询"即可（增量链路）

> **这是半结构化 Agent 的优势**：简单追问走快速路径，复杂新需求走完整任务图。

---

## 三、项目整体：怎么讲清楚项目价值

### STAR

| 维度 | 内容 |
|------|------|
| **S**ituation | 原项目基于 AgentScope 1.0.16 框架，但框架不支持 Tool Calling，核心的意图识别环节已绕开框架直接用 OpenAI SDK。3 个 SDK（agentscope+openai+anthropic）只为调一个模型。记忆系统全量注入 JSON 造成额外 token 消耗。执行过程被 spinner 黑盒遮盖 |
| **T**ask | 从 AgentScope 框架重构为原生 Anthropic SDK 实现，做到零框架依赖、全流程透明可观测、依赖最小化 |
| **A**ction | 以 learn-claude-code s20 为骨架，用 ~2000 行纯 Python 实现完整 Agent Harness；将 8 个 Agent 从 `class XxxAgent(AgentBase)` 改为 `run()` 纯函数；工具系统改为 MCP 式独立注册；记忆系统改为 .md + tool 按需拉取；调度改为依赖图并行 |
| **R**esult | Agent 业务逻辑代码减少 76%（1589→380 行），依赖从 3 个 SDK 减为 1 个，全流程 task 状态透明可追踪 |

---

### 遇到的最大困难

**困难 1：intent_agent 无限创建任务 / 死循环**

- **现象**：LLM 在 tool-use 循环中不断调 `create_task`，永不输出纯文本
- **根因**：Anthropic tool-use 协议下 LLM 不会自动判断何时停止调用工具
- **解决**：三层兜底——tool-use 循环硬上限 10 次（代码层）+ System Prompt 新增"停手规则"（Prompt 层）+ 意图类型速查表约束最少任务数（Prompt 层）

**困难 2：任务执行顺序错乱**

- **现象**：意图分析还没跑，其他任务先跑；旧 run 文件残留导致新旧任务混在一起
- **根因**：`data/tasks/` 目录残留上次运行文件 + 没有启动清理
- **解决**：`main_loop` 启动时调用 `clear_all_tasks()` 清空残留 + `validate_and_repair()` 后验修复

**困难 3：Python 3.9 兼容性**

- **现象**：`str | None` 联合类型语法（PEP 604）在 Python 3.9 上不兼容
- **解决**：7 个文件全部替换为 `Optional[X]`

---

### 如果重新做

1. **Prompt 管理统一化**：当前 8 个 Agent 的 SYSTEM_PROMPT 分散在 8 个文件，改一个规则要改多处。应该引入统一的 `assemble_system_prompt()`，静态段集中管理（详见《提示词管理方案.md》）
2. **上下文压缩**：当前 `_collect_previous_results()` 无截断保护，前序 Agent 输出全量注入。随着 Agent 数量和输出长度增长，需要引入 tool_result 预算和 LLM 摘要压缩（详见《上下文压缩方案.md》）
3. **错误恢复更细粒度**：当前模型降级是整个 run 级别。理想情况是单次 tool-use 失败后只重试该 tool，不影响已成功的 tool 调用
4. **引入分层模型策略**：规划和反思用强模型，格式化输出和简单查询用小模型

---

### 为什么不用 LangChain / CrewAI / AutoGen？

> "这些框架帮你做决策（'该调哪个 tool、该分几步'），但你失去了对决策过程的控制。当模型行为不符合预期时，框架层是黑盒，很难定位是 prompt 的问题还是框架替你做的某个决定。Anthropic SDK 原生方案的好处是：你写的每一行代码都是你自己的——`messages.create()` 就是你发给 API 的内容，`tools` 就是你定义的工具，tool_use 循环就是你自己写的 while 循环。出问题时，你清楚地知道是 prompt 不够好还是 tool handler 有 bug。这种'完全透明'的确定性在面对复杂业务逻辑时反而更可靠。"

---

## 四、简历版描述

### 模板 1：偏工程实现（推荐）

> 设计并实现基于 Anthropic SDK 的零框架多智能体差旅规划系统。采用两层架构——依赖图调度层（`main_loop`）+ 8 个独立 Agent 执行层，实现任务动态创建、`blockedBy` 依赖声明、`can_start()` 自动发现最大并行度与 `asyncio.gather` 并行调度。实现 MCP 式 Tool Server 系统（5 个 Server / 7 个 tool），tool 从 Agent 剥离为独立文件，新增 tool 零改动 Agent 代码。构建双层 .md 记忆系统，Agent 通过 tool 按需拉取替代 JSON 全量注入。支持多轮对话与上下文消歧。从 AgentScope 框架重构后，业务逻辑代码减少 76%（1589→380 行），依赖从 3 个 SDK 减为 1 个。

### 模板 2：偏技术亮点

> 将 Agent 系统从 AgentScope 框架重构为原生 Anthropic SDK 实现，解决原框架不支持 Tool Calling、LLM 调用链路黑盒、依赖冗余（3 SDK→1）等架构瓶颈。核心设计：Durable Task System 以 JSON 持久化 task 状态并基于依赖图并行调度；MCP 式 tool 独立注册与按需组装；.md frontmatter 记忆系统实现 Pull 式按需读取；`validate_and_repair()` 后验校验修复 LLM 生成的残缺任务图。代码量 2071 行，含完整测试覆盖（pytest + mock LLM，秒级运行）。

### 模板 3：简约一段式

> 多智能体差旅规划系统（Anthropic SDK / 零框架依赖）。8 个纯函数 Agent + 依赖图并行调度 + MCP 式 Tool Server 按需组装 + .md 双层记忆。从 AgentScope 重构后代码减少 76%，依赖 3→1 SDK。支持多轮对话、追问消歧、增量任务链。

---

## 五、Agent 方法论对照：MiniMind vs 差旅助手

| 维度 | MiniMind（模型训练） | 差旅助手（Agent 系统） |
|------|---------------------|----------------------|
| 核心能力 | 从零理解 LLM 内部机制 | 从零理解 Agent 系统设计 |
| 架构亮点 | Qwen3 架构压缩 + 全链路训练 | 两层架构 + 依赖图调度 + MCP 式工具 |
| 核心决策 | 非均匀压缩：宽度保守/层数激进/词表极限 | 半结构化：LLM 决定做什么，代码决定怎么做 |
| 最大困难 | 64M 小模型的 reward 稀疏问题 | intent_agent 无限创建任务 + 任务图残缺 |
| 重构叙事 | 有（MiniMind v1→v2→v3，架构逐版对齐 Qwen3） | 有（AgentScope→原生 SDK，代码减 76%） |
| 量化结果 | 64M，单卡 3090 2h/3¥ | 2071 行，代码减 76%，依赖 3→1 SDK |
| 设计文档 | compression.md, resume | BUG_FIXES, 上下文压缩方案, 提示词管理方案, 多线程更改, 工作流模拟, 代码阅读指南 |
