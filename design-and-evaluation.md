# Design and Evaluation

## 1. Architecture Overview

The system runs as a single free-tier-compatible FastAPI service combining the web UI, agent orchestrator, in-process MCP server, local ChromaDB vector store, and synthetic JSON data.

    +-------------------------------------------------------------------+
    |                        User / Browser / API                       |
    +---------------------------------+---------------------------------+
                                      | HTTP (GET /, GET /health, POST /chat)
                                      v
    +-------------------------------------------------------------------+
    |                       FastAPI Web App (app.py)                    |
    |                 static/index.html  |  /chat  |  /health           |
    +---------------------------------+---------------------------------+
                                      |
                                      v
    +-------------------------------------------------------------------+
    |               Agent Orchestrator (agent/orchestrator.py)          |
    |  - Dynamic MCP tool discovery (list_tools)                        |
    |  - Multi-step tool-calling loop                                   |
    |  - Operational trace & citation extraction                        |
    +------------------+----------------------------------+-------------+
                       | MCP Call (in-process)            | OpenAI-compat API
                       v                                  v
    +----------------------------------+   +----------------------------+
    |    MCP Server (mcp_server/)      |   |       LLM Provider         |
    |  - search_policy_documents       |   |  Gemini (gemini-3.5-flash- |
    |  - get_policy_section            |   |  lite) via OpenAI-compat   |
    |  - lookup_employee_profile       |   |  endpoint                  |
    |  - check_pto_balance             |   +----------------------------+
    |  - lookup_benefits_status        |
    |  - create_mock_hr_ticket         |
    +--------+-----------------+-------+
             |                 |
             v                 v
    +----------------+  +---------------------------+
    |  RAG Pipeline  |  |   Synthetic Mock Data     |
    |  ChromaDB +    |  | mock_data/                |
    |  Gemini Embed  |  |  - employees.json         |
    |  (POL-001–014) |  |  - pto_balances.json      |
    |                |  |  - benefits_status.json   |
    |                |  |  - manager_mappings.json  |
    |                |  |  - mock_tickets.json      |
    +----------------+  +---------------------------+

## 2. Design Justifications

- **Manual Agent Orchestration:** Built a transparent Python tool-calling loop in `agent/orchestrator.py` rather than relying on a heavy framework. This keeps dependencies minimal, makes operational traces easy to capture without exposing hidden chain-of-thought, and fits comfortably within Render's 512 MiB RAM limit.
- **MCP Server & Transport Choice:** Implemented with `mcp>=2` (`MCPServer`) exposing 6 tools. Originally tested over `stdio` subprocesses; migrated to **in-process MCP calls** for deployment so a second Python subprocess is not spawned per `/chat` request—preventing out-of-memory kills on Render's free tier while preserving dynamic MCP tool discovery and schema handling.
- **Corpus & Multi-Jurisdiction Design:** Coherent synthetic policy corpus spanning 3 formats (`.pdf`, `.md`, and `.txt`) covering global policies and regional addenda (`global`, `AU-NSW`, `US-TX`, `CA-ON`), enabling realistic jurisdictional override scenarios (e.g., NSW indefinite annual leave carryover vs. US/CA 5-day carryover cap).
- **Chunking Strategy & Metadata:** Heading-aware chunking splits on Markdown headers (`#`, `##`, `###`) and plain-text section markers (`SECTION X.`) with a sliding-window fallback (`max_chars=1200`, `overlap=150`). Every chunk stores `doc_id`, `title`, `section`, `jurisdiction`, and `source_file` metadata. Rebuilds are deterministic from scratch.
- **Embedding Model & Vector Store:** Initially built with local `all-MiniLM-L6-v2` + PyTorch, then migrated to `gemini-embedding-001` via Google AI Studio's OpenAI-compatible API so the deployed container stays well under 512 MiB RAM while keeping true dense vector semantic search in local ChromaDB (`./chroma_db`, cosine distance).
- **Safety Guardrails:**
  - System prompt requires inline `[POL-xxx, Section]` citations and separates **Policy Facts** from **Recommendations / Next Steps**.
  - Refuses out-of-scope queries (e.g., cooking recipes) and asks clarifying questions when required context (such as an employee ID) is missing.
  - Action safety: `create_mock_hr_ticket` is strictly mock and non-destructive, appending only to `mock_data/mock_tickets.json`.

## 3. MCP Tool Schemas

| Tool Name | Purpose | Data Source |
| :--- | :--- | :--- |
| `search_policy_documents` | Semantic top-k search over policy chunks with optional `jurisdiction` filter | ChromaDB (`./chroma_db`) |
| `get_policy_section` | Fetches specific sections from a policy document ID (e.g., `POL-008`) | Policy files / ChromaDB |
| `lookup_employee_profile` | Returns role, level, location, jurisdiction, employment type, and manager | `mock_data/employees.json` |
| `check_pto_balance` | Returns annual entitlement, accrued, used, remaining PTO, sick days, and carryover rule | `mock_data/pto_balances.json` |
| `lookup_benefits_status` | Returns medical, dental/vision, 401(k)/12% super, HSA, wellness, and EAP status | `mock_data/benefits_status.json` |
| `create_mock_hr_ticket` | Appends a non-destructive mock HR ticket | `mock_data/mock_tickets.json` |

## 4. Required Agentic Demo Tasks

### Demo 1: PTO Guidance (`EMP-101` — Sydney, AU-NSW)
- **User Prompt:** Asks whether employee `EMP-101` (Alice Chen) can take 3 days of PTO next week, including balance, NSW policy rules, and approval requirements.
- **Expected MCP Tool Sequence:**
  1. `lookup_employee_profile(employee_id="EMP-101")` → Identifies Alice Chen (`AU-NSW`, manager `EMP-201`).
  2. `check_pto_balance(employee_id="EMP-101")` → Confirms 12.0 remaining annual leave days (indefinite NSW NES carryover).
  3. `search_policy_documents(query="annual leave PTO approval notice period NSW", jurisdiction="AU-NSW")` and/or `get_policy_section(doc_id="POL-008", section_keyword="annual leave")` → Retrieves `POL-001` and `POL-008`.
  4. Returns grounded answer separating policy facts from next steps with inline citations.

### Demo 2: Remote Work Eligibility (`EMP-102` — Austin, US-TX)
- **User Prompt:** Asks about remote work eligibility for employee `EMP-102` (Marcus Vance) working remotely from another location.
- **Expected MCP Tool Sequence:**
  1. `lookup_employee_profile(employee_id="EMP-102")` → Identifies Marcus Vance (Austin, `US-TX`, hybrid).
  2. `search_policy_documents(query="remote work temporary relocation international travel")` → Retrieves `POL-002` (location/approval rules) and `POL-004` (InfoSec travel notification).
  3. Checks compliance and returns cited escalation/approval steps.

## 5. Evaluation Suite & Results

The 24-item evaluation set (`evaluation/eval_dataset.json`, run via `evaluation/run_eval.py`) covers single-document policy Q&A, multi-document/jurisdiction conflicts, multi-step tool workflows, ambiguous requests, escalation/out-of-scope refusals, and action safety. Full outputs are stored in `evaluation/results.json` and `evaluation/summary.md`.

### Summary Metrics (`gemini-3.5-flash-lite`)

| Metric | Result |
| :--- | :---: |
| Groundedness (Answer + Citation/Refusal) | 62.5% |
| Citation Accuracy (Policy & Workflow Items) | 83.3% |
| Tool Selection Accuracy | 87.5% |
| Multi-Step Workflow Completion Rate | 100.0% |
| Escalation / Clarification / Out-of-Scope Accuracy | 20.0% |
| Action-Safety Pass Rate | 100.0% |
| Cold-Start Latency (Item 1, local run) | 3.29 s |
| Warm-Start Latency p50 | 3.13 s |
| Warm-Start Latency p95 | 5.25 s |

*Error analysis note:* Escalation/clarification/out-of-scope accuracy (20.0%) and groundedness (62.5%) were scored with strict exact-substring keyword checks (`must_contain`), which undercounted valid paraphrased refusals and clarifying questions (for example, saying "I can only assist with AdiGrid Technologies employee questions" without literally containing both exact keywords). Render free-tier cold starts after sleep add ~50+ seconds on the first HTTP request.

### Retrieval Ablation (`top_k=3` vs. `top_k=6`)

| Setting | All Expected Docs Retrieved | Recall % |
| :--- | :---: | :---: |
| `top_k=3` | 14 / 20 | 70.0% |
| `top_k=6` | 18 / 20 | 90.0% |

Increasing retrieval from `top_k=3` to `top_k=6` improved all-expected-document recall by **+20.0 percentage points** (from 70.0% to 90.0%) with no extra LLM calls.