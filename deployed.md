# Deployment Notes

- **Platform:** Render (Free Tier Web Service — single service)
- **Live Application URL:** https://adigrid-hr-rag.onrender.com
- **Health Check URL:** https://adigrid-hr-rag.onrender.com/health
- **Chat API Endpoint:** `POST https://adigrid-hr-rag.onrender.com/chat`

## Environment Variables (Configured on Render)
- `OPENAI_API_KEY` — Gemini API key (chat completions via OpenAI-compatible endpoint)
- `OPENAI_BASE_URL` — `https://generativelanguage.googleapis.com/v1beta/openai/`
- `OPENAI_MODEL` — `gemini-3.5-flash-lite`
- `EMBED_API_KEY` — Gemini API key (embeddings via OpenAI-compatible endpoint)
- `EMBED_BASE_URL` — `https://generativelanguage.googleapis.com/v1beta/openai/`
- `EMBED_MODEL` — `gemini-embedding-001`

## Health Check Verification (`/health`)
A healthy response returns HTTP `200 OK` with:
- `"status": "ok"`
- `"app": "AdiGrid HR Policy Assistant"`
- `"mcp_status": "ok"`
- `"mcp_tools_count": 6`
- `"model": "gemini-3.5-flash-lite"`

## Free-Tier Cold-Start & Memory Notes
- **Cold Starts:** Render's free instance spins down after inactivity. The first request after sleep can take **~50 seconds or more** while the container wakes up and binds Uvicorn to port `10000`.
- **Warm Latency:** Once warm, evaluation queries averaged a **p50 of 3.13 s** and **p95 of 5.25 s** (measured locally against the same `gemini-3.5-flash-lite` model).
- **Memory Optimization (512 MiB Limit):** Local PyTorch / `sentence-transformers` was replaced with `gemini-embedding-001` via API, and MCP tool calls execute in-process rather than spawning a subprocess per request.
- **API Rate Limits:** Free-tier Gemini endpoints may occasionally return transient `429 Too Many Requests` or `503 Service Unavailable` spikes during consecutive multi-step tool calls; waiting 30–60 seconds and retrying typically resolves them.