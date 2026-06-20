"""
classifier.py
─────────────
Classifies an incoming user message into one of three customer personas
using Gemini's structured JSON output mode for reliable, schema-validated
classification.

Personas
────────
  • Technical Expert   — jargon-heavy, API/code-focused queries
  • Frustrated User    — emotional, urgent, exclamation-mark language
  • Business Executive — impact/timeline/ROI-focused, brief and formal
"""

import json
from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL


def classify_customer_persona(user_message: str) -> dict:
    """
    Analyze the user's message and classify it into one of three target personas.

    Parameters
    ----------
    user_message : str
        The raw text message submitted by the customer.

    Returns
    -------
    dict
        Keys: persona (str), confidence (float 0–1), reasoning (str)
    """
    client = genai.Client(api_key=GEMINI_API_KEY)

    system_instruction = (
        "You are an advanced customer communication classification engine. "
        "Analyze the sentiment, vocabulary, tone, and intent of the incoming "
        "support message and classify it into exactly one of three personas:\n\n"
        "1. 'Technical Expert'   — Uses technical jargon, asks about APIs, code, "
        "   configuration parameters, database integrations, authentication headers, "
        "   error codes, or system logs.\n"
        "2. 'Frustrated User'    — Expresses frustration, urgency, anger, or "
        "   disappointment. Uses exclamation marks, words like 'still', 'again', "
        "   'hours', 'unacceptable', or makes demands.\n"
        "3. 'Business Executive' — Focuses on business impact, ROI, service uptime, "
        "   resolution timelines, SLA compliance, or operational costs. Concise "
        "   and formal in tone.\n\n"
        "Return your evaluation strictly in the JSON schema provided. "
        "The 'confidence' field must be a float between 0.0 and 1.0."
    )

    response_schema = {
        "type": "OBJECT",
        "properties": {
            "persona": {
                "type": "STRING",
                "enum": ["Technical Expert", "Frustrated User", "Business Executive"],
            },
            "confidence": {"type": "NUMBER"},
            "reasoning":  {"type": "STRING"},
        },
        "required": ["persona", "confidence", "reasoning"],
    }

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.1,   # Near-deterministic for classification
        ),
    )

    return json.loads(response.text)


# ─── Quick smoke-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        "Our production API key returned a 401 Unauthorized. Check bearer token scope.",
        "This is the THIRD time this week my account is locked! I need it fixed NOW!!",
        "What is the estimated SLA for resolving billing disputes affecting our Q3 revenue?",
    ]
    for msg in test_cases:
        result = classify_customer_persona(msg)
        print(f"\nMessage : {msg[:60]}...")
        print(f"Persona : {result['persona']}  (confidence: {result['confidence']:.2f})")
        print(f"Reason  : {result['reasoning']}")
