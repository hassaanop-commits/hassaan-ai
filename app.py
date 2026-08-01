"""
Hassaan AI — Personal Assistant Agent
Deployed on Hugging Face Spaces (Gradio SDK)

This file consolidates the working Colab notebook into a single deployable app.
No Colab-specific code (no google.colab, no userdata.get()).
"""

import os
import shutil
import sqlite3

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import gradio as gr


# ---------------------------------------------------------------------------
# 1. Load environment variables
# ---------------------------------------------------------------------------
# On Hugging Face Spaces, values added under Settings -> Variables and secrets
# are injected as real environment variables automatically — no extra code
# needed for that. load_dotenv() is only used as a convenience for running
# this same file locally with a .env file.
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. On Hugging Face Spaces, add it under "
        "Settings -> Variables and secrets -> New secret. "
        "Locally, put GROQ_API_KEY=... in a .env file."
    )


# ---------------------------------------------------------------------------
# 2. Initialize the Groq LLM
# ---------------------------------------------------------------------------
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    temperature=0.2,
)


# ---------------------------------------------------------------------------
# 3. Initialize memory system (SQLite)
# ---------------------------------------------------------------------------
conn = sqlite3.connect("hassaan_memory.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory TEXT
)
""")
conn.commit()


@tool
def save_memory(memory: str):
    """
    Save important information about the user.
    Use this when the user says "remember this" or shares a fact worth keeping.
    """
    cursor.execute("INSERT INTO memories (memory) VALUES (?)", (memory,))
    conn.commit()
    return "Memory saved successfully."


@tool
def recall_memory(query: str = ""):
    """
    Retrieve stored memories about the user.
    """
    cursor.execute("SELECT memory FROM memories")
    memories = cursor.fetchall()

    if not memories:
        return "No memories found."

    return "\n".join(m[0] for m in memories)


# ---------------------------------------------------------------------------
# 4. Other tools (LinkedIn generator, code reviewer, dashboard)
# ---------------------------------------------------------------------------
@tool
def linkedin_post_generator(topic: str):
    """
    Generates a professional LinkedIn post.
    Input should be the topic or achievement.
    """
    prompt = f"""
    Create a professional LinkedIn post.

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
def code_reviewer(code: str):
    """
    Reviews code and provides bugs, improvements, optimization suggestions,
    and best practices.
    """
    prompt = f"""
    You are an expert software engineer.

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
def personal_dashboard():
    """
    Shows Hassaan's personal dashboard including learning progress,
    projects, skills, and goals.
    """
    return """
    Welcome Hassaan!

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
# 5. RAG — load FAISS vector database (build it if it doesn't exist yet)
# ---------------------------------------------------------------------------
DOCS_DIR = "documents"
INDEX_DIR = "faiss_index"
os.makedirs(DOCS_DIR, exist_ok=True)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_documents(docs_dir: str = DOCS_DIR):
    documents = []
    for filename in os.listdir(docs_dir):
        path = os.path.join(docs_dir, filename)

        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif filename.lower().endswith((".txt", ".md")):
            loader = TextLoader(path, encoding="utf-8")
        else:
            continue

        documents.extend(loader.load())
    return documents


def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def load_or_build_vector_store():
    if os.path.exists(INDEX_DIR):
        try:
            return FAISS.load_local(
                INDEX_DIR, embeddings, allow_dangerous_deserialization=True
            )
        except Exception:
            pass  # fall through and try to rebuild

    raw_documents = load_documents()
    if not raw_documents:
        return None

    chunks = split_documents(raw_documents)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(INDEX_DIR)
    return store


vector_store = load_or_build_vector_store()


@tool
def knowledge_base_search(query: str):
    """
    Search Hassaan's personal documents (PDFs, notes, docs, code files) for information
    relevant to the query. Use this whenever the user asks something that might be
    answered by their own uploaded documents rather than general knowledge.
    """
    if vector_store is None:
        return "No documents have been indexed yet. Upload files in the Knowledge Base tab first."

    results = vector_store.similarity_search(query, k=4)
    if not results:
        return "No relevant information found in the documents."

    return "\n\n---\n\n".join(doc.page_content for doc in results)


# ---------------------------------------------------------------------------
# 6. Register all tools and create the agent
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
    system_prompt="""
    You are Hassaan AI — a personal AI assistant.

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
    """
)

conversation_history = []


def ask(user_input: str) -> str:
    conversation_history.append(HumanMessage(content=user_input))
    response = agent.invoke({"messages": conversation_history})
    ai_message = response["messages"][-1]
    conversation_history.append(ai_message)
    return ai_message.content


# ---------------------------------------------------------------------------
# 7. Gradio functions
# ---------------------------------------------------------------------------
def chat_fn(message: str, chat_history: list):
    if not message or not message.strip():
        return "", chat_history

    reply = ask(message)
    chat_history = chat_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    return "", chat_history


def clear_chat_fn():
    conversation_history.clear()
    return []


def add_documents_to_kb(files):
    global vector_store

    if not files:
        return "⚠️ No files selected."

    status_lines = []
    total_new_chunks = 0

    for f in files:
        file_path = f if isinstance(f, str) else f.name
        filename = os.path.basename(file_path)
        dest_path = os.path.join(DOCS_DIR, filename)
        shutil.copy(file_path, dest_path)

        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(dest_path)
        elif filename.lower().endswith((".txt", ".md")):
            loader = TextLoader(dest_path, encoding="utf-8")
        else:
            status_lines.append(f"⏭️ Skipped {filename} (unsupported file type)")
            continue

        docs = loader.load()
        doc_chunks = split_documents(docs)

        if vector_store is None:
            vector_store = FAISS.from_documents(doc_chunks, embeddings)
        else:
            vector_store.add_documents(doc_chunks)

        total_new_chunks += len(doc_chunks)
        status_lines.append(f"✅ {filename} — {len(doc_chunks)} chunks added")

    if total_new_chunks:
        vector_store.save_local(INDEX_DIR)
        status_lines.append(f"\n📚 Knowledge base updated — {total_new_chunks} new chunks indexed.")

    return "\n".join(status_lines)


def show_dashboard_fn():
    return personal_dashboard.invoke({})


def show_memories_fn():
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
                    "They're chunked, embedded, and added to the FAISS index immediately.</div>"
                )
                file_upload = gr.File(
                    file_count="multiple",
                    file_types=[".pdf", ".txt", ".md"],
                    label="Upload documents",
                )
                upload_btn = gr.Button("➕ Add to Knowledge Base", variant="primary")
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
    msg_box.submit(chat_fn, [msg_box, chatbot], [msg_box, chatbot])
    send_btn.click(chat_fn, [msg_box, chatbot], [msg_box, chatbot])
    clear_btn.click(clear_chat_fn, None, chatbot)

    upload_btn.click(add_documents_to_kb, file_upload, upload_status)
    dashboard_btn.click(show_dashboard_fn, None, dashboard_output)
    memory_btn.click(show_memories_fn, None, memory_output)


# ---------------------------------------------------------------------------
# 9. Launch
# ---------------------------------------------------------------------------
# server_name="0.0.0.0" makes the app reachable from outside the container
# (required by Render, and harmless everywhere else).
# PORT is injected by Render; falls back to Gradio's default 7860 locally
# or on Hugging Face Spaces.
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
