"""
Hassaan AI — Personal Assistant Agent
Deployed on Render (Gradio SDK)

Optimized for the Render Free Plan (512 MB RAM):
  - No torch / sentence-transformers in the dependency tree. Embeddings use
    FastEmbed (ONNX runtime), which is dramatically lighter than the
    HuggingFace/sentence-transformers stack.
  - The embedding model and FAISS index are lazy-loaded: nothing heavy is
    pulled into memory until the user actually chats about documents or
    uploads one. This keeps startup fast and avoids paying the RAM cost for
    features a given session never touches.
  - A small on-disk manifest tracks which chunks belong to which source
    file, so re-uploading a file replaces its old chunks instead of
    duplicating them, and the knowledge base can be cleared cleanly.
  - Per-session chat history (via gr.State) instead of one global list
    shared by every visitor, with a cap on how many turns are kept.
"""

import json
import os
import shutil
import sqlite3
import threading

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS

import gradio as gr


# ---------------------------------------------------------------------------
# 1. Environment / configuration
# ---------------------------------------------------------------------------
# On Render/Hugging Face, secrets set in the dashboard are injected as real
# environment variables automatically. load_dotenv() is only a convenience
# for running this file locally with a .env file.
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. On Render, add it under the service's "
        "Environment tab. Locally, put GROQ_API_KEY=... in a .env file."
    )

# Single shared username/password for the whole site (Gradio's built-in
# HTTP-style login screen). Same pattern as GROQ_API_KEY: read from the
# environment so the credentials never live in source control.
APP_USERNAME = os.getenv("APP_USERNAME")
APP_PASSWORD = os.getenv("APP_PASSWORD")
if not APP_USERNAME or not APP_PASSWORD:
    raise ValueError(
        "APP_USERNAME and/or APP_PASSWORD not found. On Render, add both "
        "under the service's Environment tab. Locally, put "
        "APP_USERNAME=... and APP_PASSWORD=... in a .env file."
    )

DOCS_DIR = "documents"
INDEX_DIR = "faiss_index"
MANIFEST_PATH = os.path.join(INDEX_DIR, "manifest.json")
DB_PATH = "hassaan_memory.db"

# Small, ONNX-based embedding model — no torch required, low RAM footprint.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 4

# How many chat turns (user + assistant messages) to keep in a session's
# history. Bounds both memory use and the tokens sent to the model.
MAX_HISTORY_MESSAGES = 40

os.makedirs(DOCS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. LLM
# ---------------------------------------------------------------------------
# The Groq client itself is just a thin HTTP client, so it's cheap to keep
# at module scope — unlike the embedding model, it costs nothing until used.
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    temperature=0.2,
)


# ---------------------------------------------------------------------------
# 3. Memory system (SQLite)
# ---------------------------------------------------------------------------
# A single connection is reused (cheap on RAM), guarded by a lock since
# Gradio may call into it from multiple request threads.
_db_lock = threading.Lock()
_db_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_db_conn.execute(
    """
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory TEXT NOT NULL
    )
    """
)
_db_conn.commit()


@tool
def save_memory(memory: str) -> str:
    """
    Save important information about the user.
    Use this when the user says "remember this" or shares a fact worth keeping.
    """
    if not memory or not memory.strip():
        return "Nothing to save — the memory text was empty."

    with _db_lock:
        _db_conn.execute("INSERT INTO memories (memory) VALUES (?)", (memory.strip(),))
        _db_conn.commit()
    return "Memory saved successfully."


@tool
def recall_memory(query: str = "") -> str:
    """
    Retrieve stored memories about the user.
    """
    with _db_lock:
        rows = _db_conn.execute("SELECT memory FROM memories ORDER BY id").fetchall()

    if not rows:
        return "No memories found."
    return "\n".join(row[0] for row in rows)


# ---------------------------------------------------------------------------
# 4. Other tools (LinkedIn generator, code reviewer, dashboard)
# ---------------------------------------------------------------------------
@tool
def linkedin_post_generator(topic: str) -> str:
    """
    Generates a professional LinkedIn post.
    Input should be the topic or achievement.
    """
    prompt = f"""Create a professional LinkedIn post.

Topic:
{topic}

Requirements:
- Start with an engaging hook
- Explain what was learned/built
- Mention technical details
- Keep it authentic
- Add relevant hashtags
"""
    response = llm.invoke(prompt)
    return response.content


@tool
def code_reviewer(code: str) -> str:
    """
    Reviews code and provides bugs, improvements, optimization suggestions,
    and best practices.
    """
    prompt = f"""You are an expert software engineer.

Review the following code:

```python
{code}
```

Provide:
1. Bugs or errors
2. Code quality issues
3. Performance improvements
4. Better version if needed
5. Learning points

Explain clearly.
"""
    response = llm.invoke(prompt)
    return response.content


@tool
def personal_dashboard() -> str:
    """
    Shows Hassaan's personal dashboard including learning progress,
    projects, skills, and goals.
    """
    return """Welcome Hassaan!

Current Focus:
- Agentic AI
- LangChain
- LangGraph
- RAG Systems

Skills:
- Python
- C++
- Machine Learning
- Data Science
- Generative AI

Projects:
- Hassaan AI Personal Assistant
- RAG Chatbot
- AI Applications

Current Goals:
- Build AI Agents
- Improve AI Engineering Skills
- Create Portfolio Projects
"""


# ---------------------------------------------------------------------------
# 5. RAG — lazy-loaded FastEmbed + FAISS
# ---------------------------------------------------------------------------
# Nothing here runs at import time. The embedding model (and FAISS index)
# is only created the first time it's actually needed — either a chat
# message triggers knowledge_base_search, or the user uploads a document.
# This keeps Render's startup/boot memory low and avoids loading a model
# for sessions that never touch the knowledge base.

_embeddings = None
_embeddings_lock = threading.Lock()

_vector_store = None
_vector_store_lock = threading.Lock()

# filename -> list of FAISS doc ids, so re-uploading a file replaces its
# old chunks instead of duplicating them.
_manifest: dict[str, list[str]] = {}


def get_embeddings() -> FastEmbedEmbeddings:
    """Lazily create the (lightweight, ONNX-based) embedding model."""
    global _embeddings
    if _embeddings is None:
        with _embeddings_lock:
            if _embeddings is None:  # re-check inside the lock
                _embeddings = FastEmbedEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return _embeddings


def _load_manifest() -> dict:
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_manifest() -> None:
    os.makedirs(INDEX_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(_manifest, f)


def _load_document_file(path: str):
    """Load a single PDF/TXT/MD file into LangChain Document objects."""
    lower = path.lower()
    if lower.endswith(".pdf"):
        return PyPDFLoader(path).load()
    if lower.endswith((".txt", ".md")):
        return TextLoader(path, encoding="utf-8").load()
    return []


def _split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(documents)


def get_vector_store():
    """
    Lazily load the FAISS index from disk (building it from any documents
    already in DOCS_DIR the first time it's needed). Returns None if there
    is nothing to index yet.
    """
    global _vector_store, _manifest

    if _vector_store is not None:
        return _vector_store

    with _vector_store_lock:
        if _vector_store is not None:  # re-check inside the lock
            return _vector_store

        _manifest = _load_manifest()

        if os.path.exists(INDEX_DIR) and os.path.isdir(INDEX_DIR):
            try:
                _vector_store = FAISS.load_local(
                    INDEX_DIR, get_embeddings(), allow_dangerous_deserialization=True
                )
                return _vector_store
            except Exception:
                # Corrupt or incompatible index on disk — fall through and
                # rebuild it from whatever source files are still present.
                _manifest = {}

        # No usable index yet: try to build one from DOCS_DIR.
        filenames = [
            f for f in os.listdir(DOCS_DIR)
            if f.lower().endswith((".pdf", ".txt", ".md"))
        ]
        if not filenames:
            return None

        store = None
        for filename in filenames:
            chunks = _split_documents(_load_document_file(os.path.join(DOCS_DIR, filename)))
            if not chunks:
                continue
            if store is None:
                store = FAISS.from_documents(chunks, get_embeddings())
                ids = list(store.docstore._dict.keys())
            else:
                ids = store.add_documents(chunks)
            _manifest[filename] = list(ids)

        if store is not None:
            store.save_local(INDEX_DIR)
            _save_manifest()
        _vector_store = store
        return _vector_store


@tool
def knowledge_base_search(query: str) -> str:
    """
    Search Hassaan's personal documents (PDFs, notes, docs, code files) for
    information relevant to the query. Use this whenever the user asks
    something that might be answered by their own uploaded documents rather
    than general knowledge.
    """
    store = get_vector_store()
    if store is None:
        return "No documents have been indexed yet. Upload files in the Knowledge Base tab first."

    try:
        results = store.similarity_search(query, k=RETRIEVAL_K)
    except Exception as exc:
        return f"Knowledge base search failed: {exc}"

    if not results:
        return "No relevant information found in the documents."
    return "\n\n---\n\n".join(doc.page_content for doc in results)


def add_documents_to_kb(files) -> str:
    """
    Add uploaded files to the knowledge base. Re-uploading a file with the
    same name replaces its previously indexed chunks rather than
    duplicating them.
    """
    global _vector_store, _manifest

    if not files:
        return "⚠️ No files selected."

    with _vector_store_lock:
        if _vector_store is None:
            # Ensure any existing on-disk index/manifest is picked up first.
            _vector_store = None  # get_vector_store() below will load it
        _manifest = _manifest or _load_manifest()

    # Make sure an index/manifest is loaded before we start mutating it.
    get_vector_store()

    status_lines = []
    total_new_chunks = 0

    with _vector_store_lock:
        for f in files:
            file_path = f if isinstance(f, str) else f.name
            filename = os.path.basename(file_path)

            if not filename.lower().endswith((".pdf", ".txt", ".md")):
                status_lines.append(f"⏭️ Skipped {filename} (unsupported file type)")
                continue

            dest_path = os.path.join(DOCS_DIR, filename)
            try:
                shutil.copy(file_path, dest_path)
                docs = _load_document_file(dest_path)
                chunks = _split_documents(docs)
            except Exception as exc:
                status_lines.append(f"❌ {filename} — failed to load ({exc})")
                continue

            if not chunks:
                status_lines.append(f"⏭️ Skipped {filename} (no extractable text)")
                continue

            # Prevent duplicates: drop any chunks previously indexed for
            # this filename before adding the new ones.
            old_ids = _manifest.get(filename)
            if old_ids and _vector_store is not None:
                try:
                    _vector_store.delete(ids=old_ids)
                except Exception:
                    pass  # ids may already be gone; safe to ignore

            if _vector_store is None:
                _vector_store = FAISS.from_documents(chunks, get_embeddings())
                new_ids = list(_vector_store.docstore._dict.keys())
            else:
                new_ids = _vector_store.add_documents(chunks)

            _manifest[filename] = list(new_ids)
            total_new_chunks += len(chunks)
            status_lines.append(f"✅ {filename} — {len(chunks)} chunks indexed")

        if total_new_chunks and _vector_store is not None:
            _vector_store.save_local(INDEX_DIR)
            _save_manifest()
            status_lines.append(f"\n📚 Knowledge base updated — {total_new_chunks} new chunks indexed.")

    return "\n".join(status_lines)


def clear_knowledge_base() -> str:
    """Remove all indexed documents and reset the FAISS index from scratch."""
    global _vector_store, _manifest

    with _vector_store_lock:
        _vector_store = None
        _manifest = {}
        if os.path.exists(INDEX_DIR):
            shutil.rmtree(INDEX_DIR, ignore_errors=True)
        if os.path.exists(DOCS_DIR):
            shutil.rmtree(DOCS_DIR, ignore_errors=True)
        os.makedirs(DOCS_DIR, exist_ok=True)

    return "🗑️ Knowledge base cleared. Upload new documents to start indexing again."


# ---------------------------------------------------------------------------
# 6. Agent
# ---------------------------------------------------------------------------
tools = [
    save_memory,
    recall_memory,
    linkedin_post_generator,
    code_reviewer,
    personal_dashboard,
    knowledge_base_search,
]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""You are Hassaan AI — a personal AI assistant.

You help with:
- Programming
- Artificial Intelligence
- Data Science
- Machine Learning
- Learning new concepts
- Productivity
- Project development

You have a professional, intelligent, and helpful personality.
Explain things clearly and practically. If you don't know something, say so.

You can also:
- Remember important information (save_memory) and recall it (recall_memory)
- Generate LinkedIn posts (linkedin_post_generator)
- Review code (code_reviewer)
- Show the personal dashboard (personal_dashboard)
- Search Hassaan's own documents for answers (knowledge_base_search) — use this
  whenever a question could be about content from his uploaded files rather than
  general knowledge

Use tools whenever they are relevant to the request.
""",
)


def ask(user_input: str, history: list) -> tuple[str, list]:
    """Run one turn of the agent against a session's own message history."""
    history = list(history) + [HumanMessage(content=user_input)]

    try:
        response = agent.invoke({"messages": history})
        ai_message = response["messages"][-1]
    except Exception as exc:
        return f"⚠️ Something went wrong while generating a response: {exc}", history

    history = history + [ai_message]
    # Cap history length to bound memory/token usage for long sessions.
    if len(history) > MAX_HISTORY_MESSAGES:
        history = history[-MAX_HISTORY_MESSAGES:]

    return ai_message.content, history


# ---------------------------------------------------------------------------
# 7. Gradio callbacks
# ---------------------------------------------------------------------------
def chat_fn(message: str, chat_history: list, agent_history: list):
    if not message or not message.strip():
        return "", chat_history, agent_history

    reply, agent_history = ask(message, agent_history)
    chat_history = chat_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", chat_history, agent_history


def clear_chat_fn():
    return [], []


def show_dashboard_fn() -> str:
    return personal_dashboard.invoke({})


def show_memories_fn() -> str:
    memories_text = recall_memory.invoke("")
    if memories_text == "No memories found.":
        return "🧠 No memories saved yet. Ask Hassaan AI to remember something in the Chat tab."

    lines = [line for line in memories_text.split("\n") if line.strip()]
    return "\n".join(f"• {line}" for line in lines)


# ---------------------------------------------------------------------------
# 8. UI layout
# ---------------------------------------------------------------------------
HASSAAN_CSS = """
.gradio-container {
    background: radial-gradient(circle at top, #161b26 0%, #0b0e14 60%) !important;
}
#hassaan-header {
    text-align: center;
    padding: 28px 0 6px 0;
}
#hassaan-header h1 {
    font-size: 2.3rem;
    margin-bottom: 4px;
    background: linear-gradient(90deg, #00e5ff, #8a7dff 60%, #ff6ad5);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700;
}
#hassaan-header p {
    color: #93a0b3;
    font-size: 0.95rem;
    margin-top: 0;
}
.hassaan-card {
    background: #161a24 !important;
    border: 1px solid rgba(0, 229, 255, 0.12) !important;
    border-radius: 18px !important;
    padding: 14px !important;
    box-shadow: 0 0 30px rgba(0, 229, 255, 0.04);
}
.hassaan-subtitle {
    color: #93a0b3;
    font-size: 0.9rem;
    margin-bottom: 10px;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="violet", neutral_hue="slate"),
    css=HASSAAN_CSS,
    title="Hassaan AI",
) as demo:

    # Per-browser-session agent message history (separate from the display
    # history shown in the Chatbot widget). Using gr.State means each
    # visitor gets their own history instead of everyone sharing one global
    # list that grows without bound.
    agent_history_state = gr.State([])

    gr.Markdown(
        '<div id="hassaan-header">'
        '<h1>🦇 Hassaan AI</h1>'
        '<p>Your personal AI assistant — chat, memory, documents & more</p>'
        '</div>'
    )

    with gr.Tabs():

        with gr.Tab("💬 Chat"):
            with gr.Group(elem_classes="hassaan-card"):
                chatbot = gr.Chatbot(type="messages", height=520, show_label=False)
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask Hassaan AI anything...",
                        show_label=False,
                        scale=8,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("🗑️ Clear Chat", size="sm")

        with gr.Tab("📁 Knowledge Base"):
            with gr.Group(elem_classes="hassaan-card"):
                gr.Markdown(
                    "<div class='hassaan-subtitle'>Upload PDF, TXT, or Markdown files. "
                    "They're chunked, embedded, and added to the FAISS index immediately. "
                    "Re-uploading a file with the same name replaces its old content.</div>"
                )
                file_upload = gr.File(
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                    label="Upload documents",
                )
                with gr.Row():
                    upload_btn = gr.Button("➕ Add to Knowledge Base", variant="primary")
                    clear_kb_btn = gr.Button("🗑️ Clear Knowledge Base", size="sm")
                upload_status = gr.Textbox(label="Status", interactive=False, lines=6)

        with gr.Tab("📊 Dashboard"):
            with gr.Group(elem_classes="hassaan-card"):
                dashboard_btn = gr.Button("Show Dashboard", variant="primary")
                dashboard_output = gr.Textbox(label="Dashboard", interactive=False, lines=16)

        with gr.Tab("🧠 Memories"):
            with gr.Group(elem_classes="hassaan-card"):
                memory_btn = gr.Button("Show Memories", variant="primary")
                memory_output = gr.Textbox(label="Stored Memories", interactive=False, lines=16)

    # Events
    msg_box.submit(chat_fn, [msg_box, chatbot, agent_history_state], [msg_box, chatbot, agent_history_state])
    send_btn.click(chat_fn, [msg_box, chatbot, agent_history_state], [msg_box, chatbot, agent_history_state])
    clear_btn.click(clear_chat_fn, None, [chatbot, agent_history_state])

    upload_btn.click(add_documents_to_kb, file_upload, upload_status)
    clear_kb_btn.click(clear_knowledge_base, None, upload_status)
    dashboard_btn.click(show_dashboard_fn, None, dashboard_output)
    memory_btn.click(show_memories_fn, None, memory_output)


# ---------------------------------------------------------------------------
# 9. Launch
# ---------------------------------------------------------------------------
# server_name="0.0.0.0" makes the app reachable from outside the container
# (required by Render, harmless everywhere else). PORT is injected by
# Render; falls back to Gradio's default 7860 locally. auth=(...) puts a
# login screen in front of the entire app, using the shared credentials
# from APP_USERNAME / APP_PASSWORD.
PORT = int(os.environ.get("PORT", 7860))

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=PORT,
        auth=(APP_USERNAME, APP_PASSWORD),
        auth_message="🦇 Hassaan AI — please sign in to continue.",
    )
