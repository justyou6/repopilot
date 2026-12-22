# RepoPilot

> 开源 Issue 智能分诊与知识库 Agent —— 让维护者更快地分类、查重和回应 Issue。

🚧 **正在构建（Day 1）** · 个人独立项目 · 仅使用公开数据

## 为什么做这个项目

开源仓库的 Issue 区里，大量问题重复、信息不全，维护者需要在分类、查重、翻文档和回复之间来回切换。RepoPilot 的目标是：输入一个新 Issue，Agent 自动理解它、调用工具、检索证据，并给出可审核的处理建议。

核心场景：

- 判断 Issue 类型，给出标签建议
- 找到相似的历史 Issue，判断是否重复
- 检索仓库文档和历史讨论，给出引用来源
- 发现缺失信息（版本、复现步骤、日志等），生成追问
- 为维护者起草回复；评论、打标等写操作默认需要人工确认

## 目标能力

| 能力 | 实现方向 |
|---|---|
| Agent 编排 | OpenAI Agents SDK：Tools、Handoffs、Sessions |
| 工具调用 | Function Calling 封装 Issue / 文档 / 标签工具 |
| 检索增强 | 向量 + BM25 混合检索，基于公开仓库文档与历史 Issue |
| 评测 | 公开历史 Issue 评测集；zero-shot / 固定工作流 / Agent 三组对比 |
| 工程化 | FastAPI + SSE、Pydantic、超时重试、缓存降级、Docker Compose |
| 安全 | 输入/输出 Guardrails、prompt injection 防护、写操作人工审批 |
| 可观测性 | Tracing 记录工具调用、延迟与 token 成本 |

## 架构草图（MVP 目标）

```mermaid
flowchart LR
    U[Web UI] -->|HTTP + SSE| API[FastAPI]
    API --> A[Triage / Orchestrator Agent]
    A --> T1[search_similar_issues]
    A --> T2[search_repo_docs]
    A --> T3[get_issue_detail]
    A --> T4[draft_reply]
    T1 --> V[(Vector + BM25 index)]
    T2 --> V
    T3 --> G[GitHub REST API]
    A --> H[Human approval for writes]
```

## Roadmap

- [x] Day 0 — 初始化仓库、README、MIT License、Python .gitignore
- [ ] M1 — 采集公开 GitHub Issues，构建可复现评测集与 zero-shot 基线
- [ ] M2 — 单 Agent + 3–5 个工具 + 结构化输出
- [ ] M3 — 仓库文档 RAG + 相似 Issue 混合检索
- [ ] M4 — 多 Agent Handoffs、Sessions、Guardrails、人工审批
- [ ] M5 — 评测：zero-shot / 固定工作流 / Agent 对比与失败案例分析
- [ ] M6 — FastAPI SSE + MCP + Tracing + Docker Compose
- [ ] M7 — 演示视频、结果表格、v1.0 release

## 数据与评测原则

- 数据来源：`fastapi/fastapi` 等公开仓库的历史 Issue（只读公开数据，不向他人仓库写入）
- 按时间切分训练/测试，避免信息泄漏
- 指标：标签 Top-1 / Top-3 Accuracy、Macro-F1、重复 Issue Recall、引用正确率、P50/P95 延迟、平均 token 成本
- 写进简历的每个数字都必须由仓库内脚本可复现

## 计划使用的技术栈

Python 3.11+ · OpenAI Agents SDK · FastAPI · Pydantic · GitHub REST API · Chroma 或 Qdrant（本地） + BM25 · pytest · Docker Compose · MCP

## 快速开始

> 项目正在搭建中，环境与运行说明将在 M1 完成后更新。

## 声明

本项目为个人独立学习与求职作品，不使用任何前雇主的数据、代码或内部文档；只使用公开数据与公开文档。
