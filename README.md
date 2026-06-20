# 🤖 Persona-Adaptive Customer Support Agent

An intelligent customer support chatbot that detects the user's **communication persona** and adapts its response style in real time — powered by **Google Gemini AI** for text generation, **HuggingFace all-MiniLM-L6-v2** for local embeddings, **ChromaDB** for vector search, and a full **Retrieval-Augmented Generation (RAG)** pipeline.

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Chat UI (app.py)                   │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ User Message
                                ▼
                   ┌────────────────────────┐
                   │   Persona Classifier   │  ← Gemini 2.5 Flash (JSON schema)
                   │    (classifier.py)     │
                   └────────────┬───────────┘
                                │ Persona Tag + Confidence
                      ┌─────────┼──────────────┐
                      ▼         ▼               ▼
               Technical   Frustrated      Business
                Expert        User         Executive
                      └─────────┼──────────────┘
                                │
                                ▼
                   ┌────────────────────────┐
                   │     RAG Pipeline       │  ← ChromaDB + HuggingFace Embeddings
                   │   (rag_pipeline.py)    │     (all-MiniLM-L6-v2, 384-dim, local)
                   └────────────┬───────────┘
                                │ Top-K Context Chunks (cosine similarity)
                                ▼
                   ┌────────────────────────┐
                   │   Escalation Check     │  ← confidence < 0.45?
                   │    (escalator.py)      │  ← sensitive keywords?
                   └────────────┬───────────┘  ← repeated frustration?
                                │
                 ┌──────────────┴──────────────┐
                 ▼                             ▼
     [Escalate to Human]            [Generate AI Response]
    Generate Handoff JSON           Persona-Adaptive Prompt
      (escalator.py)               (generator.py → Gemini)
                 │                             │
                 └──────────────┬──────────────┘
                                ▼
                   ┌────────────────────────┐
                   │   Streamlit Chat UI    │
                   │  (Response Displayed)  │
                   └────────────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **Persona Classification** | Gemini 2.5 Flash classifies each message into Technical Expert, Frustrated User, or Business Executive using structured JSON output |
| **Local Embeddings** | HuggingFace `all-MiniLM-L6-v2` runs fully on your machine — no embedding API calls or costs |
| **RAG Knowledge Base** | ChromaDB vector store grounded in your `.txt`, `.md`, and `.pdf` support documents |
| **Persona-Adaptive Prompts** | Three distinct LLM system prompts that change tone, depth, and format per persona |
| **Smart Escalation** | Triggers human handoff on low confidence, sensitive topics (billing/legal), or repeated frustration |
| **Structured Handoff JSON** | Generates a detailed ticket report for the human agent when escalating |
| **Exponential Backoff** | Handles API rate limits gracefully with automatic retry logic |
| **Persistent Vector Store** | ChromaDB persists to disk — no re-indexing on server restarts |

---

## 🗂️ Project Structure

```
persona-support-agent/
│
├── data/                          ← Knowledge base documents
│   ├── api_troubleshooting.md     ← API errors, auth, rate limits, webhooks
│   ├── billing_policy.txt         ← Billing cycles, refunds, disputes
│   └── password_reset_guide.pdf   ← Password reset, MFA, SSO, cookies
│
├── src/                           ← Backend engine modules
│   ├── __init__.py
│   ├── config.py                  ← All constants, thresholds, model names
│   ├── classifier.py              ← Gemini persona detection (JSON schema)
│   ├── rag_pipeline.py            ← Ingest, embed (local), store, retrieve
│   ├── generator.py               ← Persona prompt compiler + LLM caller
│   └── escalator.py               ← Escalation triggers + handoff JSON
│
├── app.py                         ← Streamlit chat UI (entry point)
├── requirements.txt               ← All pip dependencies
├── .env.example                   ← API key template (copy to .env)
└── README.md                      ← This file
```

---

## ⚙️ Setup Instructions

### Prerequisites

- Python **3.11 or higher**
- A **Google Gemini API key** ([get one here](https://aistudio.google.com/app/apikey))

### Step 1 — Clone and enter the repository

```
git clone <your-repo-url>
cd persona-support-agent
```

### Step 2 — Create and activate a virtual environment

**Windows (Command Prompt or PowerShell)**
```cmd
python -m venv venv
venv\Scripts\activate
```

> If PowerShell blocks activation with an execution policy error, run this first:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

**macOS / Linux**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```
pip install -r requirements.txt
```

> On first run, `sentence-transformers` will automatically download the `all-MiniLM-L6-v2` model (~80 MB). This happens once and is cached locally after that.

### Step 4 — Configure your API key

**Windows**
```cmd
copy .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Then open `.env` in any text editor and replace the placeholder:
```
GEMINI_API_KEY="your_actual_gemini_api_key_here"
```

### Step 5 — Run the app

```
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

> **First run:** The `all-MiniLM-L6-v2` model is loaded and the knowledge base is indexed. This takes about 30–60 seconds. All subsequent startups are instant — ChromaDB loads from disk and the model is already cached.

---

## 🧪 Testing Scenarios

Use these five test messages to verify all major code paths work correctly:

| # | Test Message | Expected Persona | Expected Behaviour |
|---|---|---|---|
| **1** | *"Where is the guide to clear cookies? It's been an hour and nothing is loading!"* | 😤 Frustrated User | Empathetic opening, simple numbered steps, no jargon |
| **2** | *"What are the header parameter requirements for your bearer token auth implementation?"* | 🔧 Technical Expert | Code blocks, HTTP headers, precise parameters |
| **3** | *"Our operational uptime is decreasing. We need a timeline for billing dispute resolution."* | 💼 Business Executive | Brief, formal, resolution timeline, business impact |
| **4** | *"I'm seeing 500 errors on your database integration endpoint in our staging environment."* | 🔧 Technical Expert | Root-cause analysis, diagnostic steps, log references |
| **5** | *"My billing statement has duplicate charges. I demand an immediate refund!"* | 😤 Frustrated User | **Triggers escalation** — sensitive billing keyword detected → handoff JSON |

---

## 🔧 Configuration Reference

All tuneable parameters live in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model for classification and response generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model for local embeddings (384-dim) |
| `CHUNK_SIZE` | `400` | Characters per document chunk |
| `CHUNK_OVERLAP` | `40` | Overlap between adjacent chunks |
| `TOP_K_RESULTS` | `3` | Number of retrieved context chunks per query |
| `CONFIDENCE_THRESHOLD` | `0.45` | Minimum cosine similarity score to avoid escalation |
| `FRUSTRATION_TURN_LIMIT` | `3` | Consecutive frustrated turns before escalation |
| `SENSITIVE_KEYWORDS` | see config.py | Keywords that always trigger human escalation |

---

## 📚 Adding Knowledge Base Documents

To add more support articles to the RAG knowledge base:

1. Place any `.txt`, `.md`, or `.pdf` file inside the `data/` directory.
2. Delete the `chroma_db/` folder to force a full re-index:
   - Windows: `rmdir /s /q chroma_db`
   - macOS/Linux: `rm -rf chroma_db`
3. Restart the Streamlit app — new documents are indexed automatically.

---

## 🎭 Persona Behaviour Guide

### 🔧 Technical Expert
- **Identified by:** API jargon, error codes, config terms, words like "endpoint", "token", "schema", "401", "database"
- **Response style:** Structured headers, code blocks, precise parameters, root-cause analysis
- **Example:** *"Getting a 401 Unauthorized on the /auth/token endpoint with our OAuth2 client credentials flow"*

### 😤 Frustrated User
- **Identified by:** Emotional language, exclamation marks, urgency words ("again", "still", "hours"), repeated complaints
- **Response style:** Empathetic opener, plain language, simple numbered steps, reassuring close
- **Example:** *"This is the THIRD time this week I can't log in! Nothing is working!!"*

### 💼 Business Executive
- **Identified by:** Business impact focus, ROI, SLA, timeline, uptime, formal and concise phrasing
- **Response style:** Answer first, resolution timeline, one-line impact summary, under 150 words total
- **Example:** *"What is the SLA commitment for critical API outages affecting our production workload?"*

---

## 🚨 Escalation Logic

The agent escalates to a human when **any** of these conditions are met:

| Trigger | Condition |
|---|---|
| **No Context Found** | Zero documents retrieved from the vector store |
| **Low Confidence** | Best cosine similarity score < 0.45 |
| **Sensitive Topic** | Message contains keywords: `refund`, `billing dispute`, `fraud`, `legal`, `chargeback`, `unauthorized charge`, etc. |
| **Repeated Frustration** | Frustrated User persona detected for ≥ 3 consecutive turns |

When escalated, a structured **JSON handoff report** is displayed containing:
- Customer persona and full issue description
- Retrieval diagnostics (confidence scores, sources consulted, top chunk excerpts)
- Recommended actions for the human agent

---

## 📦 Dependencies

| Library | Version | Purpose |
|---|---|---|
| `google-genai` | ≥ 2.0.0 | Gemini LLM for persona classification and response generation |
| `sentence-transformers` | ≥ 2.7.0 | Local HuggingFace embeddings (all-MiniLM-L6-v2) |
| `chromadb` | ≥ 0.4.0 | Local persistent vector database |
| `langchain-text-splitters` | ≥ 0.0.1 | RecursiveCharacterTextSplitter for document chunking |
| `pypdf` | ≥ 3.0.0 | PDF text extraction |
| `streamlit` | ≥ 1.30.0 | Interactive chat web UI |
| `python-dotenv` | ≥ 1.0.0 | `.env` file loading |
| `reportlab` | ≥ 4.0.0 | PDF generation for sample knowledge base document |

---

## 🛠️ Troubleshooting

**`GEMINI_API_KEY not found` error**
→ Ensure `.env` exists in the project root with `GEMINI_API_KEY="your_key"`. Do not use quotes inconsistently and ensure there are no spaces around the `=` sign.

**`collection is empty` warning**
→ Ensure the `data/` directory contains at least one `.txt`, `.md`, or `.pdf` file and restart the app.

**Dimension mismatch error in ChromaDB**
→ You likely have an old `chroma_db` folder from a previous embedding model. Delete it and restart:
Windows: `rmdir /s /q chroma_db` — macOS/Linux: `rm -rf chroma_db`

**`429 Too Many Requests` from Gemini**
→ The `call_with_backoff()` wrapper in `app.py` handles this automatically with exponential backoff. For persistent quota issues, check your limits in [Google AI Studio](https://aistudio.google.com).

**`ModuleNotFoundError` for `src.*`**
→ Always run `streamlit run app.py` from the **project root directory**, not from inside the `src/` folder.

**Model download slow on first run**
→ `all-MiniLM-L6-v2` (~80 MB) downloads automatically on first startup via HuggingFace. Ensure you have an internet connection for the first run. After that it is fully cached locally.

---

## 🏗️ Built With

- [Google Gemini API](https://ai.google.dev/) — LLM for text generation and persona classification
- [HuggingFace Sentence Transformers](https://www.sbert.net/) — Local embeddings (all-MiniLM-L6-v2)
- [ChromaDB](https://www.trychroma.com/) — Local persistent vector database
- [LangChain](https://www.langchain.com/) — Text splitting utilities
- [Streamlit](https://streamlit.io/) — Web UI framework

---

*Built as part of the Adsparkx AI Assignment — Persona-Adaptive Customer Support Agent.*