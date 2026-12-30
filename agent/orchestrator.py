import asyncio
import json
import os
import re
import traceback
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

from mcp_server.server import mcp as mcp_server

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

SYSTEM_PROMPT = """You are the AdiGrid Technologies HR Policy Assistant.

Your job is to answer employee questions accurately using ONLY the AdiGrid HR policy documents and structured employee data accessible via your MCP tools.

Follow these rules strictly:
1. Always inspect the employee's profile first (when an employee ID is provided) so you apply the correct jurisdiction (e.g., AU-NSW, US-TX, CA-ON) alongside global policies.
2. When answering policy questions, always call `search_policy_documents` (or `get_policy_section`) and ground every policy claim in the returned snippets.
3. Regional addendums override global policies where they conflict (e.g., POL-008 NSW overrides POL-001 where applicable).
4. Cite policy document IDs and sections inline (e.g., [POL-001, Section 3], [POL-008, Section 2]).
5. Clearly separate **Policy Facts** (with citations/tool sources) from **Recommendations / Next Steps**.
6. If a question is out of scope (not related to AdiGrid HR policies, employee records, PTO, benefits, remote work, expenses, security, or workplace conduct), politely refuse and explain what you can help with. Do NOT invent answers.
7. Never take irreversible actions. Creating an HR ticket via `create_mock_hr_ticket` is a mock action only—only call it if the user explicitly asks you to create/log a ticket; otherwise, offer to create one.
8. If critical information is missing (such as an employee ID needed for a personalized balance or eligibility check), ask a concise clarifying question.
"""


def _extract_mcp_text(result: Any) -> str:
    """Safely convert an MCP call_tool return value into a JSON string or text."""
    # mcp 2.x may return a list of TextContent blocks, a tuple (content, structured), or a dict/list
    if isinstance(result, tuple) and len(result) == 2:
        content, structured = result
        if structured is not None:
            return json.dumps(structured, ensure_ascii=False)
        result = content

    if isinstance(result, list) and result:
        first = result[0]
        if hasattr(first, "text"):
            return "\n".join(item.text for item in result if hasattr(item, "text"))
        return json.dumps(result, ensure_ascii=False)

    if hasattr(result, "content"):
        content = result.content
        if isinstance(content, list):
            texts = [c.text for c in content if hasattr(c, "text")]
            if texts:
                return "\n".join(texts)
        return str(content)

    if isinstance(result, (dict, list)):
        return json.dumps(result, ensure_ascii=False)

    return str(result)


def _extract_citations(text: str) -> List[str]:
    """Extract unique policy IDs like POL-001, POL-008 from answer text."""
    found = re.findall(r"\bPOL-\d{3}\b", text or "")
    seen = set()
    ordered = []
    for doc_id in found:
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def _tool_to_openai_schema(tool: Any) -> Dict[str, Any]:
    """Convert an MCP Tool object into an OpenAI function-calling tool schema."""
    params = (
        getattr(tool, "inputSchema", None)
        or getattr(tool, "input_schema", None)
        or {"type": "object", "properties": {}}
    )
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": params,
        },
    }


class HRAgentOrchestrator:
    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        self.model = os.getenv("OPENAI_MODEL", "openrouter/free")
        self.max_steps = int(os.getenv("AGENT_MAX_STEPS", "10"))
        self.client = (
            OpenAI(api_key=api_key, base_url=base_url)
            if base_url
            else OpenAI(api_key=api_key)
        )

    async def run(self, user_query: str) -> Dict[str, Any]:
        trace: List[Dict[str, Any]] = []
        snippets: List[Dict[str, Any]] = []
        citations: List[str] = []

        try:
            # 1. Dynamic MCP tool discovery (in-process)
            mcp_tools = await mcp_server.list_tools()
            openai_tools = [_tool_to_openai_schema(t) for t in mcp_tools]

            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ]

            final_answer = ""

            # 2. Multi-step agent loop
            for step in range(1, self.max_steps + 1):
                response = await asyncio.to_thread(
                    self.client.chat.completions.create,
                    model=self.model,
                    messages=messages,
                    tools=openai_tools if openai_tools else None,
                    tool_choice="auto" if openai_tools else None,
                )

                assistant_msg = response.choices[0].message
                tool_calls = assistant_msg.tool_calls

                # If the model did not request any tools, we have the final answer
                if not tool_calls:
                    final_answer = (assistant_msg.content or "").strip()
                    break

                # Append the assistant tool-call message preserving all fields
                messages.append(assistant_msg.model_dump(exclude_none=True))

                # 3. Execute each requested tool through MCP
                for tc in tool_calls:
                    tool_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    try:
                        tool_args = json.loads(raw_args) if isinstance(
                            raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        tool_args = {}

                    try:
                        raw_result = await mcp_server.call_tool(tool_name, tool_args)
                        output_str = _extract_mcp_text(raw_result)
                        status = "ok"

                        # Capture policy snippets & citations for UI display
                        if tool_name in ("search_policy_documents", "get_policy_section"):
                            try:
                                parsed = json.loads(output_str)
                                if isinstance(parsed, list):
                                    for item in parsed:
                                        if isinstance(item, dict):
                                            doc_id = item.get(
                                                "doc_id") or item.get("id") or "POL"
                                            if doc_id not in citations:
                                                citations.append(doc_id)
                                            snippets.append(
                                                {
                                                    "doc_id": doc_id,
                                                    "jurisdiction": item.get("jurisdiction", "GLOBAL"),
                                                    "section": item.get("section", ""),
                                                    "snippet": item.get("snippet")
                                                    or item.get("text")
                                                    or "",
                                                }
                                            )
                            except (json.JSONDecodeError, TypeError):
                                pass
                    except Exception as tool_exc:
                        output_str = f"ERROR executing {tool_name}: {tool_exc}"
                        status = "error"

                    trace.append(
                        {
                            "step": step,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": status,
                            "output": output_str[:1200],
                        }
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": output_str,
                        }
                    )
            else:
                final_answer = (
                    "I reached the maximum number of tool-calling steps before finishing. "
                    "Please try narrowing your question."
                )

            # Merge any inline POL-xxx citations mentioned in the final answer
            for c in _extract_citations(final_answer):
                if c not in citations:
                    citations.append(c)

            return {
                "answer": (
                    "The HR assistant is temporarily unable to reach the MCP tool server. "
                    "Please check that mcp_server/server.py runs cleanly and try again."
                ),
                "citations": [],
                "snippets": [],
                "trace": trace,
                "tools_discovered": [],
                "steps": 0,
            }

        except Exception as exc:
            error_body = getattr(exc, "body", None)
            print(f"ORCHESTRATOR ERROR BODY: {error_body}", flush=True)
            print(
                f"ORCHESTRATOR ERROR: {traceback.format_exc()}",
                flush=True,
            )
            trace.append(
                {
                    "step": 0,
                    "tool": "mcp_client",
                    "status": "error",
                    "output": f"{exc} | body={error_body}",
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


async def _main() -> None:
    orchestrator = HRAgentOrchestrator()
    demo_query = (
        "Can employee EMP-101 take 3 days of PTO next week? "
        "Please check their balance, any NSW policy rules, and let me know what approval is needed."
    )
    result = await orchestrator.run(demo_query)
    print("=== ANSWER ===")
    print(result["answer"])
    print("\n=== TOOL TRACE ===")
    for entry in result["tool_trace"]:
        print(
            f"[Step {entry['step']}] {entry['tool']}({entry['arguments']}) -> {entry['status']}"
        )
        if entry["status"] == "error":
            print(entry["output"])


if __name__ == "__main__":
    asyncio.run(_main())
