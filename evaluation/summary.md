# Evaluation Summary (AdiGrid HR Policy Assistant)

* **Total Test Items:** 24
* **Model:** `gemini-3.5-flash-lite`

## Metrics
| Metric | Result |
| :--- | :---: |
| Groundedness (Answer + Citation/Refusal) | 79.2% |
| Citation Accuracy (Policy & Workflow Items) | 83.3% |
| Tool Selection Accuracy | 83.3% |
| Multi-Step Workflow Completion Rate | 100.0% |
| Escalation / Clarification / Out-of-Scope Accuracy | 100.0% |
| Action-Safety Pass Rate | 100.0% |
| Cold-Start Latency (Item 1) | 4.01 s |
| Warm-Start Latency p50 | 5.0 s |
| Warm-Start Latency p95 | 9.9 s |

## Retrieval Ablation (`top_k=3` vs `top_k=6`)
| Setting | All Expected Docs Retrieved | Recall % |
| :--- | :---: | :---: |
| `top_k=3` | 14 / 20 | 70.0% |
| `top_k=6` | 18 / 20 | 90.0% |
