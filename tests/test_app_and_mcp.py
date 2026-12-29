import asyncio
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Ensure project root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Set a dummy key so OpenAI client initializes in CI without real secrets
os.environ.setdefault("OPENAI_API_KEY", "ci-test-placeholder-key")

# fmt: off
from app import app  # noqa: E402
from mcp_server.server import mcp as mcp_server  # noqa: E402
# fmt: on

client = TestClient(app)


def test_app_health_and_startup():
    """Verify the FastAPI app starts cleanly and /health reports MCP tools."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["mcp_status"] == "ok"
    assert data["mcp_tools_count"] >= 5
    assert "search_policy_documents" in data["mcp_tools"]


def test_mcp_tool_discovery():
    """Verify all 6 expected MCP tools are registered and discoverable."""
    tools = asyncio.run(mcp_server.list_tools())
    tool_names = {t.name for t in tools}
    expected = {
        "search_policy_documents",
        "get_policy_section",
        "lookup_employee_profile",
        "check_pto_balance",
        "lookup_benefits_status",
        "create_mock_hr_ticket",
    }
    assert expected.issubset(
        tool_names), f"Missing tools: {expected - tool_names}"


def test_mcp_simple_tool_call():
    """Verify a direct MCP tool call works against mock_data/employees.json."""
    result = asyncio.run(mcp_server.call_tool(
        "lookup_employee_profile", {"employee_id": "EMP-101"}))
    raw_text = str(result)
    assert "EMP-101" in raw_text


def test_chat_rejects_empty_query():
    """Verify /chat validates empty input without calling the LLM."""
    response = client.post("/chat", json={"query": "   "})
    assert response.status_code == 400
