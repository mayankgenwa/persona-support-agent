"""
app.py
──────
Main Streamlit entry-point for the Persona-Adaptive Customer Support Agent.

Run with:
    streamlit run app.py

Architecture
────────────
  User Message
      │
      ▼
  Persona Classifier  (classifier.py)
      │
      ├─► Persona Tag → Frustration Counter Update
      │
      ▼
  RAG Retrieval       (rag_pipeline.py)
      │
      ├─► Top-K Context Chunks (cosine similarity)
      │
      ▼
  Escalation Check    (escalator.py)
      │
      ├─► [Escalate]  → Handoff JSON displayed to user
      │
      └─► [Respond]   → Adaptive LLM Response (generator.py)
"""

import random
import sys
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is on sys.path when running from any directory
sys.path.insert(0, str(Path(__file__).parent))

load_dotenv()

from src.classifier import classify_customer_persona
from src.config import DATA_DIR, GEMINI_API_KEY
from src.generator import generate_adaptive_response
from src.rag_pipeline import LocalRAGPipeline

# ─── Page Config (must be first Streamlit call) ───────────────────────────────
st.set_page_config(
    page_title="Persona-Adaptive Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main chat area */
    .main .block-container { padding-top: 1.5rem; }

    /* Chat bubbles */
    [data-testid="stChatMessage"] { border-radius: 12px; margin-bottom: 0.5rem; }

    /* Escalation alert banner */
    .escalation-banner {
        background: linear-gradient(135deg, #ff6b6b22, #ff6b6b11);
        border-left: 4px solid #ff6b6b;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
    }

    /* Persona badge */
    .persona-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Subtle divider */
    hr { border: none; border-top: 1px solid #e0e0e0; }
</style>
""", unsafe_allow_html=True)


# ─── Utility: Exponential Backoff Wrapper ─────────────────────────────────────

def call_with_backoff(func, *args, max_retries: int = 5, **kwargs):
    """
    Call func(*args, **kwargs) with exponential backoff on failure.
    Useful for handling transient Gemini API rate-limit errors.
    """
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            if attempt == max_retries - 1:
                raise exc
            wait = (2 ** attempt) + random.uniform(0.0, 1.0)
            time.sleep(wait)


# ─── RAG Pipeline (cached — initialised once per server process) ──────────────

@st.cache_resource(show_spinner="📚 Loading knowledge base — please wait...")
def initialize_rag_pipeline() -> LocalRAGPipeline:
    pipeline = LocalRAGPipeline()
    pipeline.ingest_all_documents(DATA_DIR)
    return pipeline


# ─── Session State Defaults ───────────────────────────────────────────────────

defaults = {
    "messages":         [],     # list of chat turn dicts
    "frustration_count": 0,     # consecutive Frustrated User turns
    "last_persona":     None,   # most recently classified persona
    "kb_ready":         False,  # flag: knowledge base loaded
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🤖 Agent Control Panel")
    st.markdown("---")

    # API Key check
    if not GEMINI_API_KEY:
        st.error("⚠️ **GEMINI_API_KEY not set.**\n\nAdd it to your `.env` file and restart.")
    else:
        st.success("✅ Gemini API Key loaded")

    st.markdown("---")

    # Persona display
    st.markdown("### 🎭 Detected Persona")
    persona_meta = {
        "Technical Expert":   ("🔧", "#2196F3", "Technical Expert"),
        "Frustrated User":    ("😤", "#FF5722", "Frustrated User"),
        "Business Executive": ("💼", "#4CAF50", "Business Executive"),
    }
    if st.session_state.last_persona:
        icon, color, label = persona_meta[st.session_state.last_persona]
        st.markdown(
            f'<div class="persona-badge" style="background:{color}22; color:{color}; '
            f'border:1px solid {color}55;">{icon} {label}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Awaiting first message…")

    st.markdown("---")

    # Escalation status
    st.markdown("### 🚦 Escalation Status")
    any_escalated = any(m.get("escalated") for m in st.session_state.messages)
    if any_escalated:
        st.error("⚠️ Escalated to Human Agent")
    else:
        st.success("✅ Auto-handling Active")

    # Frustration counter
    if st.session_state.frustration_count > 0:
        st.markdown(
            f"**Frustration turns:** {st.session_state.frustration_count} / 3",
        )

    st.markdown("---")

    # Stats
    st.markdown("### 📊 Session Stats")
    total    = len([m for m in st.session_state.messages if m["role"] == "user"])
    escalated = sum(1 for m in st.session_state.messages if m.get("escalated"))
    col1, col2 = st.columns(2)
    col1.metric("Queries", total)
    col2.metric("Escalated", escalated)

    st.markdown("---")

    # Clear conversation
    if st.button("🗑️ Clear Conversation", use_container_width=True, type="secondary"):
        for key in ["messages", "frustration_count", "last_persona"]:
            st.session_state[key] = [] if key == "messages" else (0 if key == "frustration_count" else None)
        st.rerun()

    st.markdown("---")
    st.caption("Powered by Gemini + ChromaDB RAG")


# ─── Main Header ──────────────────────────────────────────────────────────────

st.title("🤖 Persona-Adaptive Customer Support Agent")
st.markdown(
    "*Powered by **Gemini AI + RAG** — automatically adapts its response style "
    "to your communication persona.*"
)
st.markdown("---")

# ─── Welcome Message ─────────────────────────────────────────────────────────

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "👋 **Welcome!** I'm your AI-powered support agent.\n\n"
            "I can help you with:\n"
            "- 🔑 **Account & password issues**\n"
            "- ⚙️ **API authentication and integration errors**\n"
            "- 💳 **Billing questions and invoice requests**\n\n"
            "Just type your question below and I'll adapt my response to your needs!"
        )

# ─── Chat History ─────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.write(msg["content"])

            # Escalation banner
            if msg.get("escalated"):
                st.markdown(
                    f'<div class="escalation-banner">'
                    f'⚠️ <strong>Escalation Triggered</strong> — '
                    f'{msg.get("escalation_reason", "")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if msg.get("handoff_summary"):
                    with st.expander("📋 Human Agent Handoff Report", expanded=True):
                        st.code(msg["handoff_summary"], language="json")

            # Debug expander
            with st.expander("🔍 Debug Info", expanded=False):
                dcol1, dcol2 = st.columns(2)
                with dcol1:
                    st.markdown(f"**Persona:** `{msg.get('persona', 'N/A')}`")
                    st.markdown(f"**Escalated:** {'Yes ⚠️' if msg.get('escalated') else 'No ✅'}")
                with dcol2:
                    st.markdown(f"**Best Score:** `{msg.get('best_score', 'N/A')}`")
                    if msg.get("sources"):
                        st.markdown(f"**Sources:** `{', '.join(msg['sources'])}`")


# ─── Chat Input ───────────────────────────────────────────────────────────────

rag_pipeline = initialize_rag_pipeline()

if user_input := st.chat_input("Describe your issue here…"):

    # Render user message immediately
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        placeholder = st.empty()

        try:
            # ── Step 1: Classify persona ──────────────────────────────────
            with st.spinner("🎭 Analysing communication style…"):
                classification = call_with_backoff(classify_customer_persona, user_input)
            persona    = classification["persona"]
            confidence = classification["confidence"]
            st.session_state.last_persona = persona

            # Track consecutive frustration turns
            if persona == "Frustrated User":
                st.session_state.frustration_count += 1
            else:
                st.session_state.frustration_count = 0

            # ── Step 2: Retrieve context ──────────────────────────────────
            with st.spinner("🔍 Searching knowledge base…"):
                context_chunks = call_with_backoff(rag_pipeline.retrieve_context, user_input)

            # ── Step 3: Generate adaptive response ────────────────────────
            with st.spinner("✍️ Generating personalised response…"):
                result = call_with_backoff(
                    generate_adaptive_response,
                    user_query=user_input,
                    persona=persona,
                    context_chunks=context_chunks,
                    frustration_count=st.session_state.frustration_count,
                )

            # ── Step 4: Render response ───────────────────────────────────
            placeholder.write(result["response"])

            if result["escalated"]:
                st.markdown(
                    f'<div class="escalation-banner">'
                    f'⚠️ <strong>Escalation Triggered</strong> — '
                    f'{result["escalation_reason"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if result["handoff_summary"]:
                    with st.expander("📋 Human Agent Handoff Report", expanded=True):
                        st.code(result["handoff_summary"], language="json")

            # ── Step 5: Debug info ────────────────────────────────────────
            best_score = max((c["score"] for c in context_chunks), default=0.0)
            sources    = sorted({c["source"] for c in context_chunks})

            with st.expander("🔍 Debug Info", expanded=False):
                dc1, dc2 = st.columns(2)
                with dc1:
                    st.markdown(f"**Persona:** `{persona}` (conf: `{confidence:.2f}`)")
                    st.markdown(f"**Escalated:** {'Yes ⚠️' if result['escalated'] else 'No ✅'}")
                with dc2:
                    st.markdown(f"**Best Score:** `{best_score:.4f}`")
                    if sources:
                        st.markdown(f"**Sources:** `{', '.join(sources)}`")

            # Persist to session state
            st.session_state.messages.append({
                "role":             "assistant",
                "content":          result["response"],
                "persona":          persona,
                "escalated":        result["escalated"],
                "escalation_reason":result.get("escalation_reason"),
                "best_score":       f"{best_score:.4f}",
                "sources":          sources,
                "handoff_summary":  result.get("handoff_summary"),
            })
            st.rerun()

        except Exception as exc:
            error_msg = str(exc)
            placeholder.error(f"❌ **Error:** {error_msg}")
            if "API_KEY" in error_msg.upper() or "INVALID" in error_msg.upper():
                st.info("💡 Please check that your `GEMINI_API_KEY` in `.env` is valid and has Gemini API access.")
            else:
                st.info("💡 If this persists, check your internet connection and API rate limits.")

    
