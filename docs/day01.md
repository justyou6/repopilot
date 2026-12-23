# RepoPilot — Day 01 学习任务清单

> 日期：2026-12-22　｜　目标：不依赖 Agents SDK，先真正理解工具调用是怎么跑起来的。
>
> 已提交到仓库：https://github.com/justyou6/repopilot/blob/main/docs/day01.md

## 今日目标

用 Python 和任意 OpenAI 兼容的 Chat Completions 接口，**手写**一个带工具的对话循环：

```
模型提出工具调用 → 你的代码执行函数 → 把结果发回模型 → 模型给出最终答案
```

## 任务清单

- [ ] 建虚拟环境，安装最小依赖：`openai`、`python-dotenv`
- [ ] 在仓库根目录创建 `.env`（不要提交到 Git），配置你的 LLM API Key、Base URL、模型名
- [ ] 阅读官方文档：Chat Completions 的 `messages`、`tools`、`tool_calls`、`role=tool` 消息格式
- [ ] 写 `experiments/day01_manual_tool_loop.py`：定义 2–3 个本地小工具（例如 `add(a, b)`、`get_time(city)`）
- [ ] 循环：调用模型 → 检查 `tool_calls` → 执行对应函数 → 追加 tool 消息 → 再次调用模型；设置最多 5 步防止死循环
- [ ] 跑 3 个用例：不需要工具的问答、需要 1 个工具的问答、可连续调用 2 个工具的问答
- [ ] 写 `notes/day01.md`：记录 token、`temperature`、Function Calling 流程、你还不懂的问题
- [ ] 提交并推送：`day01: hand-written tool calling loop`

## 参考流程（自己写，不要直接复制成完整代码）

1. 准备 messages：system 设定角色，user 提出任务。
2. 调用 chat completions 时传入 `tools`（每个工具有 name、description、JSON Schema 参数）。
3. 如果 assistant 消息包含 `tool_calls`：对每个 call 解析 `function.name` 和 `function.arguments`，在本地分发到对应函数。
4. 把 assistant 的 tool_calls 消息和每条 `role=tool`（带 `tool_call_id`）的结果追加回 messages。
5. 再次调用模型；没有 tool_calls 时输出最终内容并结束。
6. 给循环设最大步数，并打印每次模型返回的 token usage。

## 验收标准

- 不复制 Agent SDK 示例，脚本是你自己一个函数一个函数写出来的；
- 能不看资料画/讲出完整流程：User → Model(tool_calls) → Your code executes → tool message → Model(final answer)；
- 能回答：为什么必须先执行工具再把结果发回模型？`tool_call_id` 有什么用？怎样避免无限循环？
- 能说出 `temperature` 调高/调低分别适合什么任务；
- 能说出 token 与上下文窗口是什么，为什么长对话需要裁剪或摘要。

## 必须能脱稿回答的问题

1. 什么是 token？一次请求的输入和输出都会消耗 token 吗？
2. `temperature` 和 `top_p` 分别控制什么？写代码/抽取 JSON 时应该怎么设？
3. 模型是真的"执行"了工具，还是只输出了调用请求？谁真正执行函数？
4. 为什么回传工具结果时要带 `tool_call_id`？不带会怎样？
5. 什么条件下循环结束？为什么要设置最大步数？

## 今天不要做

- 不要装 Agents SDK、不要做 RAG、不要做 GitHub Issue 数据采集；
- 不要背 Transformer 公式或看 CS336；先把工具调用跑通。

## 当天结束时要有的产物

```text
experiments/day01_manual_tool_loop.py
notes/day01.md
```

## 时间建议（约 4–6 小时）

| 时间 | 内容 |
|---|---|
| 30 分钟 | 环境搭建、申请/确认 API Key、运行最小 chat 请求 |
| 60 分钟 | 读官方文档的 Function Calling 部分并写下消息格式 |
| 2–3 小时 | 手写并调试工具调用循环、跑 3 个用例 |
| 60 分钟 | 写 `notes/day01.md`，脱稿自述流程并回答上面的问题 |
| 15 分钟 | git commit + push（或先保存，稍后推送） |
