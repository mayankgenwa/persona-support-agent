"""
escalator.py
────────────
Determines whether a support query should be escalated to a human agent
and generates a structured JSON handoff report when escalation is triggered.

Escalation Triggers
───────────────────
  1. Low Retrieval Confidence  — best cosine score < CONFIDENCE_THRESHOLD
  2. Empty Retrieval           — no documents found at all
  3. Sensitive Topic Detection — billing, refund, legal keywords detected
  4. Repeated Frustration      — Frustrated User persona for ≥ FRUSTRATION_TURN_LIMIT turns
"""

from __future__ import annotations

import json

from src.config import (
    CONFIDENCE_THRESHOLD,
    FRUSTRATION_TURN_LIMIT,
    PERSONA_FRUSTRATED,
    SENSITIVE_KEYWORDS,
)


def check_escalation_triggers(
    user_query: str,
    context_chunks: list[dict],
    persona: str,
    frustration_count: int = 0,
) -> str | None:
    """
    Evaluate whether the current query must be escalated.

    Parameters
    ----------
    user_query       : str        — the raw customer message
    context_chunks   : list[dict] — retrieved RAG chunks (with 'score' key)
    persona          : str        — classified persona label
    frustration_count: int        — consecutive turns with Frustrated User persona

    Returns
    -------
    str   — human-readable escalation reason (triggers escalation)
    None  — no escalation needed (agent can handle this)
    """

    # ── Trigger 1: Empty retrieval ─────────────────────────────────────────
    if not context_chunks:
        return (
            "No relevant documents were found in the knowledge base. "
            "Cannot provide a grounded response without context."
        )

    # ── Trigger 2: Low retrieval confidence ───────────────────────────────
    best_score = max(chunk["score"] for chunk in context_chunks)
    if best_score < CONFIDENCE_THRESHOLD:
        return (
            f"Retrieval confidence too low "
            f"(best score: {best_score:.2f}, required: ≥{CONFIDENCE_THRESHOLD}). "
            "Retrieved documents may not be relevant enough to answer accurately."
        )

    # ── Trigger 3: Sensitive topic detection ──────────────────────────────
    query_lower = user_query.lower()
    for keyword in SENSITIVE_KEYWORDS:
        if keyword in query_lower:
            return (
                f"Sensitive topic detected: '{keyword}'. "
                "This issue requires direct human review and cannot be auto-resolved."
            )

    # ── Trigger 4: Repeated frustration ───────────────────────────────────
    if persona == PERSONA_FRUSTRATED and frustration_count >= FRUSTRATION_TURN_LIMIT:
        return (
            f"Customer has expressed frustration across {frustration_count} consecutive "
            "turns without resolution. Proactive human escalation recommended."
        )

    return None   # No escalation needed


def generate_handoff_summary(
    user_query: str,
    persona: str,
    context_chunks: list[dict],
    escalation_reason: str,
) -> str:
    """
    Build a structured JSON handoff report for the receiving human agent.

    The report includes the customer's issue, persona, retrieval diagnostics,
    and recommended actions to minimize the time needed for human resolution.

    Returns
    -------
    str — pretty-printed JSON string
    """
    best_score    = max((c["score"] for c in context_chunks), default=0.0)
    sources_used  = sorted({c["source"] for c in context_chunks})
    top_chunks    = [
        {"source": c["source"], "relevance": c["score"], "excerpt": c["text"][:120] + "..."}
        for c in context_chunks[:2]
    ]

    handoff_data = {
        "ticket": {
            "status":            "ESCALATED — Requires Human Agent",
            "escalation_reason": escalation_reason,
            "customer_persona":  persona,
        },
        "issue": {
            "summary":    user_query[:200] + ("..." if len(user_query) > 200 else ""),
            "full_query": user_query,
        },
        "retrieval_diagnostics": {
            "chunks_retrieved":      len(context_chunks),
            "best_confidence_score": round(best_score, 4),
            "sources_consulted":     sources_used,
            "top_chunks":            top_chunks,
        },
        "recommended_actions": [
            "Review the customer's account activity, recent invoices, and access logs.",
            "Check backend system logs for error codes related to the reported issue.",
            "Contact the customer directly via their registered email or phone number.",
            "If billing or legal concerns are raised, escalate to the Finance/Legal team.",
            "Update the customer within 1 business day with a resolution timeline.",
        ],
    }

    return json.dumps(handoff_data, indent=2)
