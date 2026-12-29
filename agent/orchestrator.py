import asyncio
import json
import os
import sys
import traceback
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

from rag.prompts import SYSTEM_PROMPT

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_TOOL_ROUNDS = 6

AGENT_SYSTEM_PROMPT = f"""{SYSTEM_PROMPT}

AGENT ORCHESTRATION RULES:
- Use the provided MCP tools to gather evidence before answering. Never guess employee details, PTO balances, or policy rules.
- If a user asks about a personal request (PTO, remote work eligibility, benefits, expenses) without providing an employee ID (e.g., EMP-101), ask for clarification rather than assuming who they are.
- Only call `create_mock_hr_ticket` when a workflow genuinely warrants logging/escalating a mock HR case, and clearly state in your answer that the ticket is a mock action.
- For complex multi-step questions, retrieve both the relevant employee/structured data AND the relevant policy documents (including regional addenda such as AU-NSW when applicable).
"""


def _mcp_tool_to_openai_schema(tool: Any) -> dict:
    """Convert an MCP tool definition into the OpenAI function-calling schema."""
    input_schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {
        "type": "object",
        "properties": {},
    }
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or f"MCP tool: {tool.name}",
            "parameters": input_schema,
        },
    }


def _extract_text_from_mcp_result(result: Any) -> str:
    """Flatten MCP CallToolResult content blocks into a string."""
    parts = []
    for item in getattr(result, "content", []) or []:
        if hasattr(item, "text") and item.text is not None:
            parts.append(item.text)
        else:
            parts.append(str(item))
    return "\n".join(parts) if parts else str(result)


class HRAgentOrchestrator:
    def __init__(self, model: str | None = None):
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        self.model = model or os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")
        self.client = OpenAI(
            api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

    async def run(self, user_query: str) -> dict[str, Any]:
        """Run a full agentic loop over MCP stdio and return answer + operational trace."""
        trace: list[dict[str, Any]] = []
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
        )

        try:
            async with AsyncExitStack() as stack:
                read, write = await stack.enter_async_context(stdio_client(server_params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()

                # 1. Discover MCP tools dynamically
                tools_response = await session.list_tools()
                mcp_tools = tools_response.tools
                openai_tools = [
                    _mcp_tool_to_openai_schema(t) for t in mcp_tools]

                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_query},
                ]

                # 2. Iterative tool-calling loop
                for step in range(1, MAX_TOOL_ROUNDS + 1):
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        tools=openai_tools,
                        tool_choice="auto",
                        temperature=0.1,
                    )
                    assistant_msg = response.choices[0].message

                    # No more tool calls -> final grounded answer
                    if not assistant_msg.tool_calls:
                        return {
                            "answer": assistant_msg.content or "",
                            "trace": trace,
                            "tools_discovered": [t.name for t in mcp_tools],
                            "steps": step,
                        }

                    # Append assistant tool-call message to history
                    messages.append(
                        {
                            "role": "assistant",
                            "content": assistant_msg.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in assistant_msg.tool_calls
                            ],
                        }
                    )

                    # Execute each requested tool via MCP
                    for tc in assistant_msg.tool_calls:
                        tool_name = tc.function.name
                        try:
                            args = json.loads(tc.function.arguments or "{}")
                        except json.JSONDecodeError:
                            args = {}

                        try:
                            mcp_result = await session.call_tool(tool_name, args)
                            raw_output = _extract_text_from_mcp_result(
                                mcp_result)
                            status = "ok"
                        except Exception as exc:
                            raw_output = json.dumps(
                                {"error": f"Tool '{tool_name}' failed: {exc}"})
                            status = "error"

                        trace.append(
                            {
                                "step": step,
                                "tool": tool_name,
                                "arguments": args,
                                "status": status,
                                "output": raw_output[:1500],
                            }
                        )

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": raw_output,
                            }
                        )

                return {
                    "answer": (
                        "I reached the maximum number of tool-calling steps without producing a final "
                        "answer. Please narrow your question or contact hr-support@adigrid.example."
                    ),
                    "trace": trace,
                    "tools_discovered": [t.name for t in mcp_tools],
                    "steps": MAX_TOOL_ROUNDS,
                }

        except Exception as exc:
            trace.append(
                {
                    "step": 0,
                    "tool": "mcp_client",
                    "status": "error",
                    "output": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                }
            )
            return {
                "answer": (
                    "The HR assistant is temporarily unable to reach the MCP tool server. "
                    "Please check that `mcp_server/server.py` runs cleanly and try again."
                ),
                "trace": trace,
                "tools_discovered": [],
                "steps": 0,
            }


def run_agent_sync(user_query: str) -> dict[str, Any]:
    """Synchronous wrapper for quick CLI tests."""
    return asyncio.run(HRAgentOrchestrator().run(user_query))


if __name__ == "__main__":
    test_query = (
        "Can employee EMP-101 take 3 days of PTO next week? "
        "Please check their balance, any NSW policy rules, and let me know what approval is needed."
    )
    result = run_agent_sync(test_query)
    print("\n=== ANSWER ===")
    print(result["answer"])
    print("\n=== TOOL TRACE ===")
    for entry in result["trace"]:
        args = entry.get("arguments", {})
        print(
            f"[Step {entry['step']}] {entry['tool']}({args}) -> {entry['status']}")
        if entry["status"] == "error":
            print(f"    ERROR: {entry['output']}")
