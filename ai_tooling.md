# AI Tooling Disclosure

This project was built with assistance from **Gemini** (architecture guidance, synthetic data generation, scaffolding, debugging, and documentation drafting). All generated code, tests, evaluation scripts, and deployment configurations were run, debugged, and verified manually.

## How AI Tools Were Used
- **Synthetic Data & Policy Corpus:** Generated the AdiGrid Technologies HR policy corpus across `.pdf`, `.md`, and `.txt` formats (`POL-001` through `POL-014`) and the 5 synthetic JSON files in `mock_data/` (`employees.json`, `pto_balances.json`, `benefits_status.json`, `manager_mappings.json`, and `mock_tickets.json`).
- **Scaffolding & Implementation:** Assisted with structuring the RAG ingestion/retrieval pipeline (`rag/`), the `MCPServer` tool definitions (`mcp_server/server.py`), the agent orchestrator (`agent/orchestrator.py`), the FastAPI web app (`app.py`, `static/index.html`), the GitHub Actions CI/CD workflow (`.github/workflows/ci.yml`), pytest checks, and the 24-item evaluation script (`evaluation/run_eval.py`).
- **Deployment Debugging:** Diagnosed Render's 512 MiB out-of-memory crashes caused by PyTorch/`sentence-transformers` and `stdio` MCP subprocesses, guiding the migration to `gemini-embedding-001` via API and in-process MCP calls.

## What Worked Well
- Quickly generating a cohesive multi-jurisdiction policy corpus (`global`, `AU-NSW`, `US-TX`, `CA-ON`) and matching synthetic employee records.
- Rapidly producing clean FastAPI boilerplate, operational tool-trace formatting, CI/CD YAML, and the `top_k=3` vs. `top_k=6` retrieval ablation script.

## What Did Not Work / Required Human Intervention
- **Free-tier memory limits:** Initial recommendations used local PyTorch + `all-MiniLM-L6-v2` and `stdio` MCP subprocesses, which worked locally on Windows but exceeded Render's 512 MiB free-tier RAM limit.
- **Formatting & config typos:** A stray `---` line copied into `requirements.txt` broke the initial CI/CD pip install and had to be removed manually.
- **Environment variable mismatches:** Needed manual verification on the Render dashboard to ensure `OPENAI_MODEL` (`gemini-3.5-flash-lite`) was not left set to `gemini-embedding-001`, and that local `.env` matched Render so evaluation results accurately reflected the deployed app.
- **Free-tier API rate limits & scoring:** Rapid back-to-back calls triggered occasional HTTP `429` / `503` spikes on free-tier APIs (requiring pacing pauses in `evaluation/run_eval.py`), and strict substring keyword matching in `run_eval.py` undercounted valid paraphrased refusals and clarifications.