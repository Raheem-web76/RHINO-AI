import asyncio
import os
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI(title="RHINO AI")

SYSTEM_PROMPT = """
You are an authentic, helpful, and sharp AI collaborator.
Provide clear, well-structured, and accurate answers.
Use Markdown formatting (bolding, lists, code blocks) when helpful.
""".strip()

# Prototype-only in-memory conversation storage. Sessions are lost on restart and
# are not shared across multiple workers.
sessions: Dict[str, List[types.Content]] = {}
session_locks: Dict[str, asyncio.Lock] = {}
MAX_HISTORY_MESSAGES = 40


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=10_000)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RHINO AI</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/dompurify@3.2.6/dist/purify.min.js"></script>
  <style>
    :root { --bg:#131314; --surface:#1e1f20; --user:#282a2c; --text:#e3e3e3; --sub:#a8c7fa; --accent:#4c8df6; }
    * { box-sizing:border-box; margin:0; padding:0; }
    body { font-family:system-ui,-apple-system,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
    header { padding:16px 24px; background:var(--surface); border-bottom:1px solid #333; display:flex; justify-content:space-between; align-items:center; }
    header h1 { font-size:1.2rem; font-weight:500; color:var(--sub); }
    button { cursor:pointer; }
    .clear-btn { background:transparent; border:1px solid #555; color:var(--text); padding:6px 12px; border-radius:6px; }
    #chat-container { flex:1; overflow-y:auto; padding:24px; display:flex; flex-direction:column; gap:20px; max-width:850px; width:100%; margin:0 auto; }
    .message { padding:14px 18px; border-radius:12px; line-height:1.6; max-width:85%; overflow-wrap:anywhere; }
    .user { background:var(--user); align-self:flex-end; border-bottom-right-radius:4px; white-space:pre-wrap; }
    .assistant { align-self:flex-start; width:100%; }
    .assistant pre { background:#000; padding:12px; border-radius:8px; overflow-x:auto; margin:10px 0; }
    .assistant code { font-family:monospace; color:var(--sub); }
    .assistant p, .assistant ul, .assistant ol { margin-bottom:10px; }
    .assistant ul, .assistant ol { margin-left:20px; }
    .input-wrapper { padding:16px 24px 24px; border-top:1px solid #222; }
    .input-box { max-width:850px; margin:0 auto; display:flex; gap:12px; background:var(--surface); padding:8px 14px; border-radius:24px; border:1px solid #444; }
    input { flex:1; min-width:0; background:transparent; border:0; color:var(--text); font-size:1rem; outline:none; padding:8px; }
    .send-btn { background:var(--accent); color:#000; font-weight:600; border:0; border-radius:18px; padding:8px 20px; }
    .send-btn:disabled { opacity:.5; cursor:not-allowed; }
    .typing { font-style:italic; color:#888; font-size:.9rem; }
  </style>
</head>
<body>
  <header><h1>RHINO AI</h1><button class="clear-btn" id="new-chat">New Chat</button></header>
  <main id="chat-container" aria-live="polite"><div class="message assistant">Hello! Ask me anything to get started.</div></main>
  <div class="input-wrapper"><form class="input-box" id="chat-form">
    <input type="text" id="prompt" placeholder="Enter a prompt here..." autocomplete="off" aria-label="Your message">
    <button class="send-btn" id="send-btn" type="submit">Send</button>
  </form></div>
  <script>
    let sessionId = newSessionId();
    const chatContainer = document.getElementById('chat-container');
    const promptInput = document.getElementById('prompt');
    const sendBtn = document.getElementById('send-btn');
    function newSessionId() { return 'session_' + crypto.randomUUID(); }

    function appendMessage(text, sender, isMarkdown = false) {
      const div = document.createElement('div');
      div.className = `message ${sender}`;
      if (isMarkdown) {
        const rendered = marked.parse(text);
        div.innerHTML = DOMPurify.sanitize(rendered);
      } else {
        div.textContent = text;
      }
      chatContainer.appendChild(div);
      chatContainer.scrollTop = chatContainer.scrollHeight;
      return div;
    }

    document.getElementById('chat-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const text = promptInput.value.trim();
      if (!text || sendBtn.disabled) return;
      appendMessage(text, 'user');
      promptInput.value = '';
      sendBtn.disabled = true;
      const loading = appendMessage('Thinking...', 'assistant typing');
      try {
        const response = await fetch('/api/chat', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId, message: text })
        });
        const data = await response.json();
        loading.remove();
        if (response.ok) appendMessage(data.reply, 'assistant', true);
        else appendMessage(`Error: ${data.detail || 'The request failed.'}`, 'assistant');
      } catch (_) {
        loading.remove();
        appendMessage('Connection error: Could not reach the backend.', 'assistant');
      } finally {
        sendBtn.disabled = false;
        promptInput.focus();
      }
    });

    document.getElementById('new-chat').addEventListener('click', () => {
      sessionId = newSessionId();
      chatContainer.replaceChildren();
      appendMessage('Started a new conversation. How can I help?', 'assistant');
      promptInput.focus();
    });
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    return HTML_TEMPLATE


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY environment variable is missing.")

    lock = session_locks.setdefault(req.session_id, asyncio.Lock())
    async with lock:
        history = sessions.get(req.session_id, [])
        updated_history = history + [
            types.Content(role="user", parts=[types.Part.from_text(text=req.message)])
        ]
        try:
            client = genai.Client(api_key=api_key)
            response = await run_in_threadpool(
                client.models.generate_content,
                model="gemini-2.5-flash",
                contents=updated_history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.7,
                ),
            )
            reply_text = response.text
            if not reply_text:
                raise ValueError("The model returned an empty response.")

            updated_history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=reply_text)])
            )
            sessions[req.session_id] = updated_history[-MAX_HISTORY_MESSAGES:]
            return {"reply": reply_text}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gemini request failed: {exc}") from exc
        finally:
            if "client" in locals():
                client.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
