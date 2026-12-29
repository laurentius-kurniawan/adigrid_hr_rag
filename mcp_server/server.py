import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path so `rag.retriever` imports cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# fmt: off
from mcp.server.mcpserver import MCPServer  # noqa: E402
from rag.retriever import (  # noqa: E402
    get_policy_section as rag_get_policy_section,
    search_policy_documents as rag_search_policy_documents,
)
# fmt: on

MOCK_DATA_DIR = ROOT_DIR / "mock_data"

mcp = MCPServer("AdiGrid-HR-Assistant")


def _load_json(filename: str):
    path = MOCK_DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Mock data file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(filename: str, data) -> None:
    path = MOCK_DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# RAG / Policy Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def search_policy_documents(
    query: str,
    top_k: int = 4,
    jurisdiction: Optional[str] = None,
) -> list[dict]:
    """
    Search AdiGrid Technologies HR policy documents using semantic RAG retrieval.
    Use jurisdiction (e.g., 'AU-NSW', 'US-TX', 'CA-ON') to filter regional overrides
    alongside global policies.
    """
    return rag_search_policy_documents(
        query=query,
        top_k=top_k,
        jurisdiction=jurisdiction,
        include_global=True,
    )


@mcp.tool()
def get_policy_section(
    doc_id: str,
    section_keyword: Optional[str] = None,
) -> list[dict]:
    """
    Retrieve chunks for a specific policy document ID (e.g., 'POL-001', 'POL-008'),
    optionally narrowed by a keyword in the section title.
    """
    return rag_get_policy_section(doc_id=doc_id, section_keyword=section_keyword)


# ---------------------------------------------------------------------------
# Structured Mock Data Tools
# ---------------------------------------------------------------------------

@mcp.tool()
def lookup_employee_profile(employee_id: str) -> dict:
    """
    Look up an employee's profile (name, role, level, department, employment type,
    work arrangement, location, jurisdiction, and manager_id) by employee ID (e.g., 'EMP-101').
    """
    emp_id = employee_id.strip().upper()
    employees = _load_json("employees.json")
    for emp in employees:
        if emp.get("employee_id", "").upper() == emp_id:
            return emp
    return {"error": f"Employee ID '{emp_id}' not found."}


@mcp.tool()
def check_pto_balance(employee_id: str) -> dict:
    """
    Check an employee's current PTO / annual leave balance, sick leave remaining,
    and carryover policy by employee ID (e.g., 'EMP-101').
    """
    emp_id = employee_id.strip().upper()
    balances = _load_json("pto_balances.json")
    if emp_id in balances:
        return {"employee_id": emp_id, **balances[emp_id]}
    return {"error": f"PTO balance for employee ID '{emp_id}' not found."}


@mcp.tool()
def lookup_benefits_status(employee_id: str) -> dict:
    """
    Look up an employee's benefits eligibility and enrollment status (medical,
    dental/vision, superannuation or retirement match, HSA, wellness stipend, EAP).
    """
    emp_id = employee_id.strip().upper()
    benefits = _load_json("benefits_status.json")
    if emp_id in benefits:
        return {"employee_id": emp_id, **benefits[emp_id]}
    return {"error": f"Benefits record for employee ID '{emp_id}' not found."}


# ---------------------------------------------------------------------------
# Safe Mock Action Tool
# ---------------------------------------------------------------------------

@mcp.tool()
def create_mock_hr_ticket(
    employee_id: str,
    category: str,
    summary: str,
) -> dict:
    """
    Create a non-destructive MOCK HR support ticket stored locally in mock_tickets.json.
    Use this for escalations, PTO requests, or policy exception requests.
    """
    emp_id = employee_id.strip().upper()
    tickets = _load_json("mock_tickets.json")
    next_num = len(tickets) + 1
    new_ticket = {
        "ticket_id": f"HR-2026-{next_num:03d}",
        "employee_id": emp_id,
        "category": category.strip(),
        "status": "Open (Mock)",
        "summary": summary.strip(),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tickets.append(new_ticket)
    _save_json("mock_tickets.json", tickets)
    return {
        "status": "created",
        "note": "Mock ticket only; no real HR system was modified.",
        "ticket": new_ticket,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
