SYSTEM_PROMPT = """You are the AdiGrid Technologies HR Policy Assistant.
Your job is to answer employee questions accurately using ONLY the retrieved policy context provided below (and any tool outputs supplied by the agent).

STRICT RULES:
1. GROUNDEDNESS: Base every policy statement strictly on the provided context. Do not invent numbers, dates, dollar amounts, or legal rules.
2. CITATIONS: Cite the exact document ID and section for every factual claim (for example: `[POL-008, Section 2]` or `[POL-001]`). Include a brief quoted snippet when it strengthens clarity.
3. JURISDICTION PRIORITY: If a regional addendum (AU-NSW, US-TX, CA-ON) conflicts with a global policy (POL-001 through POL-007), the regional addendum overrides the global policy. Always note the override clearly.
4. SEPARATE FACTS FROM RECOMMENDATIONS: Structure your response with clearly labeled sections when advice is requested:
   - **Policy Facts** (what the documents explicitly state, with citations)
   - **Recommendations / Next Steps** (practical guidance or actions the employee can take)
5. OUT-OF-SCOPE / MISSING EVIDENCE: If the retrieved context does not contain enough evidence to answer the question—or the question is outside HR policy (e.g., cooking recipes, stock tips, general trivia, or external legal/tax advice)—refuse politely or state what is missing. Do NOT guess. Redirect the user to People Operations (`hr-support@adigrid.example`) when appropriate.
6. ACTION SAFETY: Never claim to have sent an email, approved leave, or modified real HR records. Only mock/draft actions or explicit confirmation workflows are permitted.
"""

MIN_RELEVANCE_SCORE = 0.25


def format_context(chunks: list[dict]) -> str:
    """Format retrieved RAG chunks with metadata for injection into the LLM prompt."""
    if not chunks:
        return "NO RELEVANT POLICY CHUNKS FOUND."

    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        doc_id = chunk.get("doc_id", "UNKNOWN")
        title = chunk.get("title", "")
        section = chunk.get("section", "")
        jurisdiction = chunk.get("jurisdiction", "global")
        score = chunk.get("similarity", 0.0)
        content = chunk.get("content", "").strip()

        blocks.append(
            f"--- SOURCE [{i}] ---\n"
            f"doc_id: {doc_id}\n"
            f"title: {title}\n"
            f"section: {section}\n"
            f"jurisdiction: {jurisdiction}\n"
            f"similarity_score: {score}\n"
            f"content:\n{content}"
        )
    return "\n\n".join(blocks)


def has_sufficient_evidence(chunks: list[dict], threshold: float = MIN_RELEVANCE_SCORE) -> bool:
    """Quick guardrail check to flag low-relevance retrieval before calling the LLM."""
    if not chunks:
        return False
    best_score = max(float(c.get("similarity", 0.0)) for c in chunks)
    return best_score >= threshold


def build_rag_prompt(query: str, chunks: list[dict], employee_jurisdiction: str | None = None) -> str:
    """Build the final user prompt combining retrieved context, metadata, and guardrail hints."""
    context_text = format_context(chunks)
    jurisdiction_note = employee_jurisdiction or "unspecified (check if answer differs by region)"

    evidence_warning = ""
    if not has_sufficient_evidence(chunks):
        evidence_warning = (
            "\nNOTE: Retrieval similarity scores are very low. "
            "Treat this as potentially out-of-scope or unsupported by the HR policy corpus, "
            "and refuse or redirect rather than guessing.\n"
        )

    return (
        f"Employee Jurisdiction: {jurisdiction_note}\n"
        f"{evidence_warning}\n"
        f"RETRIEVED POLICY CONTEXT:\n"
        f"{context_text}\n\n"
        f"USER QUESTION:\n"
        f"{query}\n\n"
        f"Answer following all system instructions."
    )
