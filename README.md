---
title: Hassaan AI
emoji: 🦇
colorFrom: cyan
colorTo: purple
sdk: gradio
sdk_version: 6.14.0
app_file: app.py
pinned: false
---

# Hassaan AI — Personal Assistant Agent

A personal AI agent built with **LangChain** + **Groq (openai/gpt-oss-120b)**.

**Capabilities:**
- Chat with multi-turn memory
- Permanent memory (SQLite) — remember & recall facts
- LinkedIn post generator
- Code reviewer
- Personal dashboard
- RAG knowledge base — answers questions from your own uploaded PDF/TXT/Markdown files
  (FAISS + HuggingFace `all-MiniLM-L6-v2` embeddings)

## Deploy on Hugging Face Spaces

This Space requires one secret:

| Secret name | Value |
|---|---|
| `GROQ_API_KEY` | Your Groq API key from [console.groq.com](https://console.groq.com) |

Add it under **Settings → Variables and secrets → New secret** on this Space.

## Deploy on Render

1. Push this folder to a GitHub repository.
2. On [render.com](https://render.com) → **New +** → **Web Service** (or **Blueprint**
   to use the included `render.yaml`).
3. Connect the GitHub repo.
4. If configuring manually (not using the Blueprint):
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
   - **Environment Variable:** `GROQ_API_KEY` = your Groq API key
5. Deploy. Render assigns a public `.onrender.com` URL automatically.

## Notes

- Both platforms have an ephemeral filesystem on free tiers: uploaded documents
  and saved memories persist while the app is awake, but reset on a
  restart/sleep cycle unless persistent storage is added.
- On Render's free tier, the app spins down after inactivity — the first
  request after idling takes ~30-60 seconds to wake up.
