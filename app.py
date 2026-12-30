import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.orchestrator import HRAgentOrchestrator
from mcp_server.server import mcp as mcp_server

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"

app = FastAPI(
    title="AdiGrid HR Policy Assistant",
    description="Agentic RAG HR Policy Assistant powered by MCP and FastAPI",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

orchestrator = None


def _get_orchestrator() -> HRAgentOrchestrator:
    global orchestrator
    if orchestrator is None:
        orchestrator = HRAgentOrchestrator()
    return orchestrator


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    snippets: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    tools_discovered: list[str]
    steps: int


def _extract_citations_and_snippets(
    answer: str, trace: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Pull cited POL-XXX IDs from the answer and tool outputs, plus supporting snippets."""
    doc_ids = set(re.findall(r"POL-\d{3}", answer))
    snippets: list[dict[str, Any]] = []

    for entry in trace:
        tool_name = entry.get("tool", "")
        raw = entry.get("output", "")
        if tool_name in {"search_policy_documents", "get_policy_section"} and isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                items = parsed if isinstance(
                    parsed, list) else parsed.get("results", [parsed])
                for item in items:
                    if isinstance(item, dict) and item.get("doc_id"):
                        doc_ids.add(item["doc_id"])
                        snippets.append(
                            {
                                "doc_id": item.get("doc_id"),
                                "section": item.get("section", ""),
                                "jurisdiction": item.get("jurisdiction", "global"),
                                "snippet": str(item.get("content", item.get("snippet", "")))[:350],
                            }
                        )
            except Exception:
                pass

    return sorted(doc_ids), snippets[:6]


@app.get("/", include_in_schema=False)
async def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(
            status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/health")
async def health_check():
    """Return service health and MCP tool registration status."""
    mcp_status = "ok"
    tools: list[str] = []
    try:
        discovered = await mcp_server.list_tools()
        tools = [t.name for t in discovered]
    except Exception as exc:
        mcp_status = f"error: {exc}"

    return {
        "status": "ok" if mcp_status == "ok" else "degraded",
        "app": "AdiGrid HR Policy Assistant",
        "mcp_status": mcp_status,
        "mcp_tools_count": len(tools),
        "mcp_tools": tools,
        "model": os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini"),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    result = await _get_orchestrator().run(query)
    answer = result.get("answer", "")
    trace = result.get("trace", [])
    citations, snippets = _extract_citations_and_snippets(answer, trace)

    return ChatResponse(
        answer=answer,
        citations=citations,
        snippets=snippets,
        tool_trace=trace,
        tools_discovered=result.get("tools_discovered", []),
        steps=result.get("steps", 0),
    )
