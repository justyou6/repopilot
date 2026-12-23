# RepoPilot 部署后的学习计划

> 部署已完成（本地 http://127.0.0.1:8000 + private GitHub repo）。
> 下面按“能讲清楚、能改动、能拿面试”排序。每天 2–4 小时，约 2–3 周。

## 第 1 周：把当前代码读透，能改动

### Day 1 — 对比手写循环 vs Agents SDK
- 对照 `experiments/day01_manual_tool_loop.py` 与 `app/agent.py` / `app/tools.py`。
- 必须能回答：`tool_calls`、`tool_call_id`、`role="tool"` 各是什么；Agents SDK 替你做了什么；为什么我们关闭了 DeepSeek 的 thinking。
- 动手：在 `day01_manual_tool_loop.py` 里新增一个工具（如 `multiply(a, b)`）。

### Day 2 — 工具与结构化输出
- 读 `app/schemas.py` 与 `app/tools.py`，理解 `TriageDecision` 每个字段为什么存在，function tool 的参数 schema 从哪来。
- 理解 `MAX_TURNS`、`output_type`、`reasoning` 内容与 `usage`。
- 动手：给 `search_similar_issues` 增加一个参数（比如 `min_score`），并同步改 docstring，观察模型能否正确传入。

### Day 3 — 检索原理
- 读 `app/retrieval.py`：tokenize → BM25 公式 → TF-IDF 权重 → RRF 融合。
- 自己用 `get_retriever("train").search(...)` 跑几个查询，记录 top-5 结果。
- 必须能解释：BM25 的 k1/b 做什么；TF-IDF 的 IDF 为什么降低高频词权重；RRF 如何把两个排序合并；为什么 MVP 没用 dense embedding。

### Day 4 — FastAPI / SSE / 前端
- 读 `app/main.py` 与 `app/static/index.html`，理解 `/api/triage` 和 `/api/triage/stream` 的区别。
- 动手：把网页上“方法”一列中 `rag_baseline` 的名称改成中文，确认刷新后生效。
- 用 `http://127.0.0.1:8000/docs` 调一次 `POST /api/triage`。

### Day 5 — 评测与错误分析
- 读 `scripts/run_eval.py`，理解 Accuracy / Macro-F1 / 混淆矩阵 / latency / tokens 的计算。
- 读 `docs/error_analysis.md` 和 `data/eval_results.json` 里的 8 条错分样本。
- 必须能回答：为什么 Agent 准确率和 RAG 基线一样？那 Agent 的价值是什么？为什么小样本 60 条不够？
- 动手：跑一次 `pytest -q`，并跑一次 `run_eval.py --samples 6` 验证评测能复现。

### 第 1 周输出
- 一条 3 分钟的脱稿讲解：“RepoPilot 的数据流、Agent 的决策过程、评测结论”。
- 一次自己提的 PR/commit（哪怕只改一个 docstring）。

## 第 2 周：做一次真正的改进并量化

按优先级选 1–2 个做，不要同时开很多坑：

1. **补 feature/question 边界**：按错误分析的建议，在 instructions 或工具里增加中间判断，重跑 60 条评测，看 feature 召回率是否提升。把前后结果写进 `data/eval_summary.md`。
2. **降低 Agent 成本**：限制工具调用次数、缩短 body 截断长度、降低输出字段长度，对比 token / 延迟是否下降、准确率是否保持。
3. **实现 dense embedding 对比**：例如引入 `sentence-transformers` 或轻量 embedding 模型，与当前 TF-IDF + BM25 做同样 top-k 召回评估（需要自己构造检索标签或人工评估）。
4. **补测试**：新增一个 `tests/test_agent.py`，mock 模型或对工具层做测试；保证 `pytest -q` 全部通过。

> 重要：调 prompt / 阈值时，不要用测试集反复调到“看起来更好”；至少留出一部分样本人为只看一次，或另建验证集。当前 60 条测试集已经用于报告结果。

## 第 3 周：补 Agent 工程能力（选一项做透）

- **Sessions 多轮追问**：用户补充版本、复现步骤后继续同一对话，会话状态保存。
- **Handoffs 多 Agent**：例如 Triage Agent 把“查重”交给 Duplicate Agent；必须用评测证明是否值得。
- **MCP**：把 `search_similar_issues` 暴露为本地 MCP server，用 Agents SDK 的 MCP 工具接入。
- **人工审批流**：先对自有测试仓库做“评论草稿 → 人工确认 → 发布”的最小流程，并加权限与审计日志。
- **Docker**：启动 Docker Desktop，实际执行 `docker compose up --build`，修掉镜像构建/依赖问题。
- **可观测性**：接入 Langfuse / OpenTelemetry 或落盘 trace，跟踪每次工具调用和失败。

## 每天 30 分钟的基础补课（与项目穿插）

- LLM API 与消息格式：OpenAI Chat Completions / DeepSeek Tool Calls 官方文档。
- Python：类型注解、Pydantic、`async/await`、`requests/httpx`。
- FastAPI：路由、响应模型、StreamingResponse。
- 向量检索：cosine similarity、BM25、Top-k Recall、Rerank。
- 评测：Accuracy、Precision/Recall/F1、混淆矩阵、baseline 的意义。
- 安全：Prompt Injection、最小权限、human-in-the-loop。

## 面试前必须能回答的 12 个问题

1. RepoPilot 的数据是怎么来的？为什么可以拿历史标签当评测 ground truth？
2. 为什么用 BM25 + TF-IDF 向量，而不是只用一种？RRF 是怎么融合的？
3. Function Calling 的完整消息流程是什么？`role="tool"` 和 `tool_call_id` 为什么必须？
4. Agents SDK 在循环里替你做了什么？你自己写了什么？
5. Pydantic 结构化输出解决了什么问题？模型返回非法 JSON 怎么办？
6. 为什么 `temperature=0`、`thinking disabled`？对结果有什么影响？
7. 为什么 Agent 和 RAG 基线准确率差不多？那它的价值是什么？
8. 60 条评测够吗？怎么扩到 300 条？如何避免评测集泄漏？
9. 你遇到过哪些错分样本？说明标签边界或数据噪声问题。
10. 如果生产化，怎么做鉴权、限流、超时、缓存、监控和人工审批？
11. 如果用户输入里有 prompt injection，代码目前能防住什么、不能防住什么？
12. 下一步优化什么？预期指标是什么？怎么验证？

## 面试用真实数据（来自已跑评测，勿编造）

- 测试集：NLBSE'24，60 条分层抽样（20/20/20），seed=42，`deepseek-flash`，thinking disabled，temperature=0，并发 4。
- zero-shot：Accuracy 0.7833，Macro-F1 0.7802。
- RAG 固定流程：Accuracy 0.8667，Macro-F1 0.8637。
- RepoPilot Agent：Accuracy 0.8667，Macro-F1 0.8661；平均每条 3.2 个工具、约 7,875 输入 tokens、平均延迟约 3.5 秒、P95 约 4.66 秒。
- 结论：检索把准确率从 78.3% 提到 86.7%；Agent 与 RAG 基线持平，但额外产出解释、缺失信息、草稿和工具证据。这个诚实的结论比“Agent 完胜”更能经得住追问。

## 作品集整理清单

- [ ] 更新 GitHub README 的 “Quick start / Results / Limitations” 与本文件。
- [ ] 做 30–60 秒屏幕录制：选样例 → 点击开始分诊 → 结果与证据卡片。
- [ ] 在简历上只写已完成的事实：OpenAI Agents SDK + 3 个工具 + FastAPI SSE + 60 条评测；不要写未做的 MCP/Handoffs/多 Agent。
- [ ] 清理测试数据里的临时结果（`data/*.log`、`*.pid` 已在 .gitignore 中）。
- [ ] 确认 `.env` 没有被提交（当前已 gitignore）。
