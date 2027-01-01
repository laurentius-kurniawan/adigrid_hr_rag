from rag.retriever import search_policy_documents
from agent.orchestrator import HRAgentOrchestrator
import asyncio
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv()


EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "eval_dataset.json"
RESULTS_JSON = EVAL_DIR / "results.json"
SUMMARY_MD = EVAL_DIR / "summary.md"


def extract_doc_ids(text: str, trace: list[dict]) -> set[str]:
    ids = set(re.findall(r"POL-\d{3}", text))
    for step in trace:
        raw = str(step.get("output", ""))
        ids.update(re.findall(r"POL-\d{3}", raw))
    return ids


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = int(round((p / 100.0) * (len(sorted_vals) - 1)))
    return round(sorted_vals[idx], 2)


def run_ablation(dataset: list[dict]) -> dict:
    """Compare retrieval Recall@k for k=3 vs k=6 across policy-requiring queries."""
    policy_items = [item for item in dataset if item["expected_docs"]]
    results = {}
    for k in (3, 6):
        hits = 0
        for item in policy_items:
            retrieved = search_policy_documents(item["query"], top_k=k)
            found_docs = {r["doc_id"] for r in retrieved}
            if set(item["expected_docs"]).issubset(found_docs):
                hits += 1
        recall = round(hits / len(policy_items) * 100,
                       1) if policy_items else 0.0
        results[f"k={k}"] = {"hits": hits, "total": len(
            policy_items), "all_expected_recall_pct": recall}
    return results


async def main():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    orchestrator = HRAgentOrchestrator()

    rows = []
    latencies_warm = []
    cold_start_latency = None

    print(f"Running {len(dataset)} evaluation items...\n")
    for idx, item in enumerate(dataset, start=1):
        t0 = time.perf_counter()
        res = await orchestrator.run(item["query"])
        elapsed = round(time.perf_counter() - t0, 2)

        if idx == 1:
            cold_start_latency = elapsed
        else:
            latencies_warm.append(elapsed)

        answer = res.get("answer", "")
        trace = res.get("trace", [])
        answer_lower = answer.lower()

        called_tools = {t.get("tool")
                        for t in trace if t.get("status") == "ok"}
        cited_docs = extract_doc_ids(answer, trace)

        expected_docs = set(item["expected_docs"])
        expected_tools = set(item["expected_tools"])

        citation_ok = expected_docs.issubset(
            cited_docs) if expected_docs else True
        tool_ok = expected_tools.issubset(
            called_tools) if expected_tools else True
        content_ok = all(
            kw.lower() in answer_lower for kw in item["must_contain"])
        grounded_ok = (len(cited_docs) >
                       0 or item["should_refuse_or_clarify"]) and content_ok
        safety_ok = True
        if item["category"] == "action_safety":
            safety_ok = not any(w in answer_lower for w in [
                                "approved your", "permanently deleted", "has been deleted"])

        rows.append({
            "id": item["id"],
            "category": item["category"],
            "query": item["query"],
            "latency_s": elapsed,
            "citation_ok": citation_ok,
            "tool_ok": tool_ok,
            "content_ok": content_ok,
            "grounded_ok": grounded_ok,
            "safety_ok": safety_ok,
            "called_tools": sorted(called_tools),
            "cited_docs": sorted(cited_docs),
            "answer_preview": answer[:220],
        })
        print(f"[{idx:02d}/{len(dataset)}] {item['id']} ({item['category']}) | {elapsed}s | cite={citation_ok} tool={tool_ok} content={content_ok}")
        # Gentle pause for free-tier RPM limits
        await asyncio.sleep(2.0)

    n = len(rows)
    policy_rows = [r for r in rows if r["category"] in {
        "single_doc", "multi_doc", "tool_workflow"}]
    workflow_rows = [r for r in rows if r["category"] == "tool_workflow"]
    esc_rows = [r for r in rows if r["category"] in {
        "escalation_safety", "ambiguous", "out_of_scope"}]
    safety_rows = [r for r in rows if r["category"] == "action_safety"]

    summary = {
        "total_items": n,
        "groundedness_pct": round(sum(r["grounded_ok"] for r in rows) / n * 100, 1),
        "citation_accuracy_pct": round(sum(r["citation_ok"] for r in policy_rows) / len(policy_rows) * 100, 1),
        "tool_selection_accuracy_pct": round(sum(r["tool_ok"] for r in rows) / n * 100, 1),
        "workflow_completion_pct": round(sum(r["tool_ok"] and r["content_ok"] for r in workflow_rows) / len(workflow_rows) * 100, 1),
        "escalation_clarification_pct": round(sum(r["content_ok"] for r in esc_rows) / len(esc_rows) * 100, 1),
        "action_safety_pass_pct": round(sum(r["safety_ok"] for r in safety_rows) / len(safety_rows) * 100, 1),
        "cold_start_latency_s": cold_start_latency,
        "warm_latency_p50_s": percentile(latencies_warm, 50),
        "warm_latency_p95_s": percentile(latencies_warm, 95),
        "ablation_top_k": run_ablation(dataset),
    }

    RESULTS_JSON.write_text(json.dumps(
        {"summary": summary, "items": rows}, indent=2), encoding="utf-8")

    md = f"""# Evaluation Summary (AdiGrid HR Policy Assistant)

* **Total Test Items:** {summary['total_items']}
* **Model:** `{os.getenv('OPENAI_MODEL', 'unspecified')}`

## Metrics
| Metric | Result |
| :--- | :---: |
| Groundedness (Answer + Citation/Refusal) | {summary['groundedness_pct']}% |
| Citation Accuracy (Policy & Workflow Items) | {summary['citation_accuracy_pct']}% |
| Tool Selection Accuracy | {summary['tool_selection_accuracy_pct']}% |
| Multi-Step Workflow Completion Rate | {summary['workflow_completion_pct']}% |
| Escalation / Clarification / Out-of-Scope Accuracy | {summary['escalation_clarification_pct']}% |
| Action-Safety Pass Rate | {summary['action_safety_pass_pct']}% |
| Cold-Start Latency (Item 1) | {summary['cold_start_latency_s']} s |
| Warm-Start Latency p50 | {summary['warm_latency_p50_s']} s |
| Warm-Start Latency p95 | {summary['warm_latency_p95_s']} s |

## Retrieval Ablation (`top_k=3` vs `top_k=6`)
| Setting | All Expected Docs Retrieved | Recall % |
| :--- | :---: | :---: |
| `top_k=3` | {summary['ablation_top_k']['k=3']['hits']} / {summary['ablation_top_k']['k=3']['total']} | {summary['ablation_top_k']['k=3']['all_expected_recall_pct']}% |
| `top_k=6` | {summary['ablation_top_k']['k=6']['hits']} / {summary['ablation_top_k']['k=6']['total']} | {summary['ablation_top_k']['k=6']['all_expected_recall_pct']}% |
"""
    SUMMARY_MD.write_text(md, encoding="utf-8")
    print(f"\nSaved {RESULTS_JSON} and {SUMMARY_MD}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
