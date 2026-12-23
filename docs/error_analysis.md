# RepoPilot Agent 错误分析（60 条测试样本）

数据来自 `data/eval_results.json` 的 `methods.agent.results`；测试集来自 NLBSE'24，与训练集仓库相同但样本不同。

## 混淆矩阵（行=gold，列=pred）

| gold \ pred | bug | feature | question | 合计 |
|---|---:|---:|---:|---:|
| bug | 19 | 0 | 1 | 20 |
| feature | 1 | 16 | 3 | 20 |
| question | 1 | 2 | 17 | 20 |

- 总体 Accuracy：52/60 = 86.67%；Macro-F1：0.8661。
- 60 条中 0 条失败；其中 `test-0373` 的结构化输出解析失败后由 JSON 模式兜底恢复，并在工具轨迹中标记为 `structured_output_recovery`。
- Agent 平均每次调用 3.2 个工具（包括标签规则、相似 Issue 检索、对照样例）。

## 失败模式

1. **feature ↔ question 边界最模糊**：feature 的召回率只有 0.80，3 条 feature 被判成 question。
   - 例：`test-0413` / `test-0420` 的正文里包含“有没有等价的函数/最大支持多少？”这类提问句，模型按“提问”判断；但数据标注为 feature。
   - 反向：`test-1091` 是“有没有计划实现 TX_LOCKED_MULTISIG？”的提问，但带有明确的新功能提案，标注为 question。
   - 结论：是否“提出新能力”与“当前语气是不是问句”容易冲突。下一版可以让 Agent 明确展示“是否提出了新的功能需求”的二选一判断，再映射到标签。

2. **bug ↔ question**：`test-1334` 正文描述了一个崩溃/终止，但历史标注是 question；`test-0072` 标题里说“not sure if bug or not”，被判断为提问。说明标注本身可能受 issue 模板、报告者意图影响，不能仅靠关键词“crash/error”。

3. **feature ↔ bug**：`test-0759` 的文本看似在讲 Ctrl+Click 行为“以前能用，现在不行”，模型判为 bug，但 gold 是 feature。边界取决于原始 maintainer 的标注意图，存在噪声。

## 下一步（按性价比排序）

1. 将 feature/question 的判定拆成“是否提出新能力或功能增强”的中间问题，再加入少量边界 few-shot；预期最能补 feature 召回。
2. 增加“不确定时”的置信度校准/输出选择，而不是强行分类；可只对高置信度自动处理，其余转人工。
3. 分析历史标注噪声，必要时在评测中报告人工复核子集。
4. 简化工具调用（例如首次检索已得 5 条同类标签时不再调用 `lookup_examples_by_label`），把平均延迟从约 3.5s 降下来；但要同时验证准确率不降。
