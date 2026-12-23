# RepoPilot

> 开源 Issue 智能分诊与知识库 Agent：用工具调用让模型先找证据，再给出标签建议、理由和回复草稿。

**个人独立项目 · MVP 已可本地运行**　|　Python 3.11　|　OpenAI Agents SDK　|　DeepSeek　|　FastAPI

## 这个项目做什么

输入一个 GitHub Issue（仓库名、标题、正文），RepoPilot 会：

1. 调用工具检索历史 Issue 知识库，找出相似的真实 Issue 及其历史标签；
2. 对照 `bug` / `feature` / `question` 的标签定义，给出一个结构化分诊结论；
3. 输出置信度、判断理由、需要向提问者补充的信息、回复草稿，以及作为证据的历史 Issue 编号；
4. 通过一个本地网页查看结果和工具调用轨迹。

**MVP 是只读的**：不会自动评论、打标或关闭 GitHub Issue，所有回复只是供人工审核的草稿。

## 快速开始（Windows / 本机 F 盘）

项目路径：`F:\repopilot`。虚拟环境已创建在 `.venv`。

```powershell
cd F:\repopilot
.\.venv\Scripts\Activate.ps1

# 1. 如首次拿到项目，下载公开数据集（已下载则跳过）
python scripts\prepare_data.py

# 2. 确认 .env 中配置了 DeepSeek Key / Base URL / 模型
#    LLM_API_KEY=...
#    LLM_BASE_URL=https://api.deepseek.com
#    LLM_MODEL=deepseek-flash   （不要提交 .env）

# 3. 启动本地服务
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 **http://127.0.0.1:8000** 即可使用网页；接口文档在 **http://127.0.0.1:8000/docs**。

重新安装依赖（国内建议用镜像）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 当前实现（MVP）

```text
浏览器（单页 UI）
      │ HTTP + SSE
      ▼
FastAPI（app/main.py）
      │ POST /api/triage 或 /api/triage/stream
      ▼
RepoPilot Triage Agent（OpenAI Agents SDK，DeepSeek Chat Completions）
  ├─ get_label_guidelines        标签定义与判定规则
  ├─ search_similar_issues       相似历史 Issue 检索（BM25 + TF-IDF 向量，RRF 融合）
  └─ lookup_examples_by_label     按标签取对照样例
      │
      ▼
结构化输出 TriageDecision（Pydantic）
  label / confidence / reason / missing_info / suggested_reply / evidence_issue_ids
```

### 已实现

- **Agent 工具循环**：OpenAI Agents SDK，工具通过 Function Calling 被模型自主调用；支持错误处理、最大步数（6 turn）和超时控制。
- **检索知识库**：`app/retrieval.py` 用纯 Python 实现 BM25 + TF-IDF 稀疏向量余弦，并用 RRF 融合排名。**没有引入 dense embedding 模型**，所以启动快、CPU 即可运行。
- **数据**：公开的 NLBSE'24 Issue Report Classification 数据集，1500 条训练集历史 Issue 作为检索知识库，1500 条测试集留作评测；5 个仓库 × 3 个平衡类别（bug / feature / question）。
- **结构化输出**：Pydantic `TriageDecision`；Agent 偶尔返回非法 JSON 时，有一次基于已收集证据的 JSON 模式兜底调用，并在工具轨迹中标记 `structured_output_recovery`。
- **FastAPI 接口**：`GET /api/health`、`GET /api/examples`、`GET /api/eval-summary`、`POST /api/triage`、`POST /api/triage/stream`（SSE 进度流）。
- **本地网页**：真实样例填充、分诊结果展示、置信度、证据卡片、工具调用轨迹、评测结果表。
- **基础安全**：Issue 文本视为不可信数据；加入简单的 prompt-injection 模式筛查（只作提示，不是完整防护）；Agent 没有任何写操作工具。
- **测试**：`pytest -q`，11 个测试覆盖数据加载、混合检索、安全筛查、API 基础接口和评测辅助函数。

### 还没做 / 已知局限

- 没有实现 **Handoffs 多 Agent 协作、Sessions 多轮记忆、MCP Server、真实 GitHub API 写操作与审批流**；这些是下一步，不是已完成功能。
- 检索是稀疏词法的混合检索，不是 dense 语义 Embedding；同义改写问题会受限。
- 评测只抽样 60 条测试 Issue（不是全部 1500 条），结果应作为快速信号。
- 本机 Docker Desktop 未运行，`Dockerfile` 与 `docker-compose.yml` 已提供但**没有实际构建验证**。
- 网页/API 没有登录鉴权，仅适合本地演示，不应直接暴露到公网；`.env` 含 API Key 必须保密。

更详细的错误样本分析见 [`docs/error_analysis.md`](docs/error_analysis.md)，部署后的分阶段学习计划见 [`docs/learning_plan.md`](docs/learning_plan.md)。

## 评测结果（真实运行，2026-12-23 UTC）

设置：同一模型 `deepseek-flash`、thinking disabled、temperature=0、并发 4；测试集按类别分层抽样 60 条（20 bug / 20 feature / 20 question），随机种子 42。

| 方法 | Accuracy | Macro-F1 | 平均延迟 ms | P95 延迟 ms | 平均输入 tokens | 平均输出 tokens | 失败 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero-shot 单次分类 | 0.7833 | 0.7802 | 672.7 | 1297.2 | 687.0 | 6.0 | 0 |
| RAG 固定流程（Top-3 历史 Issue） | 0.8667 | 0.8637 | 498.4 | 864.3 | 1012.9 | 6.0 | 0 |
| **RepoPilot Agent（工具调用）** | **0.8667** | **0.8661** | 3484.9 | 4661.0 | 7875.2 | 584.7 | 0 |

**结论要诚实看：**
- 相对 zero-shot，RAG 固定流程把准确率从 78.3% 提到 86.7%，说明“检索历史相似 Issue”确实有收益。
- Agent 的标签准确率与 RAG 基线持平（86.7%），Macro-F1 略高；但它多花了约 7 倍输入 token、约 7 倍延迟，换来的是**可解释的理由、证据引用、缺失信息、回复草稿和完整工具轨迹**，而不只是标签。
- 这说明当前简单三分类任务上，Agent 的自主工具编排还不是准确率的主要来源；接下来值得优化的是推理效率、工具选择策略和上下文长度，而不是宣称 Agent 一定比固定流程强。
- 60 条中有 1 条触发了 JSON 兜底并预测正确。完整逐条结果在 `data/eval_results.json`，自动生成的摘要见 `data/eval_summary.md`。

复现评测：

```powershell
.\.venv\Scripts\python.exe scripts\run_eval.py --samples 60 --concurrency 4
```

## 项目结构

```text
F:\repopilot\
├─ app\
│  ├─ config.py          读取 .env 和路径配置
│  ├─ schemas.py         IssueInput / TriageDecision / TriageResponse 等模型
│  ├─ retrieval.py       数据加载、BM25、TF-IDF 向量、RRF 混合检索
│  ├─ tools.py           Agent 的三个只读工具 + 工具调用/证据采集
│  ├─ security.py        prompt-injection 模式筛查
│  ├─ agent.py           OpenAI Agents SDK + DeepSeek 的分诊 Agent
│  ├─ main.py            FastAPI 路由与 SSE
│  └─ static\index.html  本地演示网页
├─ scripts\
│  ├─ prepare_data.py    下载 NLBSE'24 数据集
│  └─ run_eval.py        三种方案的评测脚本
├─ tests\                pytest 测试
├─ data\
│  ├─ raw\               原始 CSV（gitignore，prepare_data.py 可重新下载）
│  ├─ eval_results.json  评测逐条结果
│  └─ eval_summary.md    评测汇总表
├─ experiments\          Day 01 手写 Function Calling 循环
├─ docs\day01.md         Day 01 学习清单
├─ requirements.txt
├─ Dockerfile / docker-compose.yml
└─ .env.example          （.env 不提交）
```

## 数据来源与致谢

- **NLBSE'24 Tool Competition on Issue Report Classification** — Kallis et al., 2024.
  https://github.com/nlbse2024/issue-report-classification
  数据集包含 5 个真实开源项目（React / TensorFlow / VS Code / Bitcoin / OpenCV）的 3000 条人工标注 Issue，类别为 bug / feature / question。本项目只使用其公开 train/test CSV 做本地知识库与评测。如需再分发数据或用于其他用途，请引用原论文并核对数据条款。
- OpenAI Agents SDK（Apache-2.0 等开源许可证）与 DeepSeek API 服务；本项目只通过用户自己的 `.env` 调用 API。

## 后续路线

- [ ] 补齐评测样本到 300+，并加入混淆矩阵、工具失败分析
- [ ] dense embedding / reranker 对比实验
- [ ] Sessions 多轮追问、Handoffs 多 Agent、MCP 工具暴露
- [ ] 人工审批流 + 仅向自有测试仓库写入评论（真实 GitHub API）
- [ ] 鉴权、限流、Docker 构建验证与更完整的 Guardrails
- [ ] 根据面试 / 简历反馈迭代 README 的“项目总结”和演示视频
