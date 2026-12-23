# RepoPilot Evaluation Summary

- Generated (UTC): 2026-12-23T11:21:14+00:00
- Dataset: NLBSE'24 issue-report-classification (test split; real labeled GitHub issues from 5 repos)
- Sample: 60 issues, stratified by class, seed=42
- Model: `deepseek-flash` (thinking disabled, temperature=0)
- Concurrency: 4

| Method | Accuracy | Macro-F1 | Avg latency (ms) | P95 latency (ms) | Avg input tokens | Avg output tokens | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero_shot | 0.783 | 0.780 | 672.7 | 1297.2 | 687.0 | 6.0 | 0 |
| rag_baseline | 0.867 | 0.864 | 498.4 | 864.3 | 1012.9 | 6.0 | 0 |
| agent | 0.867 | 0.866 | 3484.9 | 4661.0 | 7875.2 | 584.7 | 0 |

Notes:
- `zero_shot`: one LLM call from title + body.
- `rag_baseline`: fixed workflow: retrieve 3 similar labeled training issues, then one LLM call.
- `agent`: RepoPilot Agents-SDK agent with tools (label guidelines, similar issue search, lookup by label) and structured output.
- Small sample: treat numbers as a quick signal, not a publication-grade benchmark. Use `--samples 300` for a larger run.
