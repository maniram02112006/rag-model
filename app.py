"""FastAPI web application for the Indian Sign Language (ISL) RAG & CNN AI Assistant."""

from __future__ import annotations

import io
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import uvicorn

from src.cnn_predictor import ISLCnnPredictor
from src.rag_engine import ISLRagEngine

app = FastAPI(title="ISL RAG & CNN AI Assistant")

cnn = ISLCnnPredictor()
rag = ISLRagEngine(
    knowledge_csv="data/isl_knowledge.csv",
    class_names=cnn.class_names if cnn.is_available() else None,
    load_generator=True,
)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ISL RAG & CNN AI Assistant</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 980px; margin: 32px auto; padding: 0 20px; }
    h1 { margin: 0 0 6px; font-size: 1.8rem; }
    .subtitle { color: var(--muted); margin-bottom: 24px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 18px; flex-wrap: wrap; }
    .tab-btn {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600;
    }
    .tab-btn.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
    .panel {
      display: none; background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px;
    }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.9rem; color: var(--muted); margin: 12px 0 4px; }
    input, textarea {
      width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: #0f172a; color: var(--text); font-family: inherit; font-size: 0.95rem;
    }
    textarea { resize: vertical; min-height: 90px; }
    button.primary {
      margin-top: 16px; background: var(--accent); color: #0f172a; border: none;
      padding: 10px 18px; border-radius: 8px; font-weight: 700; cursor: pointer;
    }
    button.primary:hover { background: var(--accent-hover); }
    .box {
      background: #0f172a; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; min-height: 100px; white-space: pre-wrap; font-size: 0.93rem;
    }
    .status {
      padding: 10px 12px; border-radius: 8px; background: #0f172a;
      border: 1px solid var(--border); color: var(--muted); margin-bottom: 14px; font-size: 0.9rem;
    }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }
    th, td { border: 1px solid var(--border); padding: 8px; text-align: left; }
    th { background: #0f172a; color: var(--accent); }
  </style>
</head>
<body>
  <div class="container">
    <h1>Indian Sign Language (ISL) – RAG &amp; CNN AI Assistant</h1>
    <div class="subtitle">SentenceTransformers (all-MiniLM-L6-v2) + FAISS + FLAN-T5</div>

    <div class="tabs">
      <button class="tab-btn active" onclick="showTab('rag', this)">Ask RAG Assistant (Text Q&amp;A)</button>
      <button class="tab-btn" onclick="showTab('cnn', this)">CNN + RAG (Image Prediction)</button>
      <button class="tab-btn" onclick="showTab('kb', this)">Knowledge Base</button>
    </div>

    <div id="tab-rag" class="panel active">
      <div class="grid">
        <div>
          <label for="q-text">Ask a question</label>
          <input id="q-text" placeholder="Example: What does the Hello sign mean?" />
          <label for="q-sign">Optional sign name</label>
          <input id="q-sign" placeholder="Example: Hello (leave blank to search freely)" />
          <label for="q-topk">Top-K retrieved documents</label>
          <input id="q-topk" type="number" min="1" max="10" value="3" />
          <button class="primary" onclick="askRag()">Ask AI</button>
        </div>
        <div>
          <label>RAG AI answer</label>
          <div id="rag-answer" class="box"></div>
          <label>Retrieved knowledge sources</label>
          <div id="rag-sources" class="box"></div>
        </div>
      </div>
    </div>

    <div id="tab-cnn" class="panel">
      <div class="status" id="cnn-status">__CNN_STATUS__</div>
      <div class="grid">
        <div>
          <label for="img-file">Upload ISL sign image</label>
          <input id="img-file" type="file" accept="image/*" />
          <label for="img-question">Ask the AI assistant</label>
          <input id="img-question" placeholder="Example: What does this sign mean? Give an example sentence." />
          <label for="img-topk">Top-K retrieved documents</label>
          <input id="img-topk" type="number" min="1" max="10" value="3" />
          <button class="primary" onclick="askImageRag()">Predict &amp; Ask AI</button>
        </div>
        <div>
          <label>CNN prediction</label>
          <div id="cnn-pred" class="box"></div>
          <label>RAG AI answer</label>
          <div id="cnn-answer" class="box"></div>
          <label>Retrieved knowledge sources</label>
          <div id="cnn-sources" class="box"></div>
        </div>
      </div>
    </div>

    <div id="tab-kb" class="panel">
      <h3>Current Knowledge Base</h3>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>ID</th><th>Sign</th><th>Meaning</th><th>Description</th><th>Example</th><th>Notes</th></tr></thead>
          <tbody id="kb-body"></tbody>
        </table>
      </div>
      <h3 style="margin-top:24px;">Add New ISL Sign Entry</h3>
      <div class="grid">
        <div>
          <label>Sign</label><input id="kb-sign" />
          <label>Meaning</label><input id="kb-meaning" />
          <label>Description</label><input id="kb-desc" />
        </div>
        <div>
          <label>Example</label><input id="kb-example" />
          <label>Notes</label><input id="kb-notes" />
          <button class="primary" onclick="addEntry()">Add Entry &amp; Rebuild FAISS Index</button>
          <div id="kb-status" style="margin-top:10px;color:var(--accent);"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    function showTab(name, btn) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + name).classList.add('active');
      btn.classList.add('active');
      if (name === 'kb') loadKnowledge();
    }

    async function askRag() {
      const answerEl = document.getElementById('rag-answer');
      const sourcesEl = document.getElementById('rag-sources');
      answerEl.textContent = 'Thinking...';
      sourcesEl.textContent = '';
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          question: document.getElementById('q-text').value,
          sign_hint: document.getElementById('q-sign').value,
          top_k: Number(document.getElementById('q-topk').value || 3)
        })
      });
      const data = await res.json();
      answerEl.textContent = data.answer || '';
      sourcesEl.textContent = data.sources || '';
    }

    async function askImageRag() {
      const fileInput = document.getElementById('img-file');
      const predEl = document.getElementById('cnn-pred');
      const ansEl = document.getElementById('cnn-answer');
      const srcEl = document.getElementById('cnn-sources');
      if (!fileInput.files.length) { predEl.textContent = 'Please select an image.'; return; }
      predEl.textContent = 'Running...'; ansEl.textContent = ''; srcEl.textContent = '';
      const fd = new FormData();
      fd.append('image', fileInput.files[0]);
      fd.append('question', document.getElementById('img-question').value);
      fd.append('top_k', document.getElementById('img-topk').value || '3');
      const res = await fetch('/api/predict', { method: 'POST', body: fd });
      const data = await res.json();
      predEl.textContent = data.prediction || '';
      ansEl.textContent = data.answer || '';
      srcEl.textContent = data.sources || '';
    }

    async function loadKnowledge() {
      const res = await fetch('/api/knowledge');
      const data = await res.json();
      const tbody = document.getElementById('kb-body');
      tbody.innerHTML = '';
      for (const row of data.entries) {
        const tr = document.createElement('tr');
        for (const key of ['id', 'sign', 'meaning', 'description', 'example', 'notes']) {
          const td = document.createElement('td');
          td.textContent = row[key] || '';
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
    }

    async function addEntry() {
      const statusEl = document.getElementById('kb-status');
      const res = await fetch('/api/knowledge', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          sign: document.getElementById('kb-sign').value,
          meaning: document.getElementById('kb-meaning').value,
          description: document.getElementById('kb-desc').value,
          example: document.getElementById('kb-example').value,
          notes: document.getElementById('kb-notes').value
        })
      });
      const data = await res.json();
      statusEl.textContent = data.status || '';
      loadKnowledge();
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE.replace("__CNN_STATUS__", cnn.status_message)


@app.post("/api/ask")
async def api_ask(payload: dict) -> JSONResponse:
    question = str(payload.get("question", "")).strip()
    if not question:
        return JSONResponse({"answer": "Please enter a question.", "sources": ""})
    sign_hint = str(payload.get("sign_hint", "")).strip() or None
    top_k = int(payload.get("top_k", 3))
    answer, sources = rag.rag_answer(question=question, predicted_sign=sign_hint, top_k=top_k)
    return JSONResponse({"answer": answer, "sources": sources})


@app.post("/api/predict")
async def api_predict(
    image: UploadFile = File(...),
    question: str = Form("Explain this sign."),
    top_k: int = Form(3),
) -> JSONResponse:
    if not cnn.is_available():
        return JSONResponse({"prediction": cnn.status_message, "answer": "", "sources": ""})

    try:
        raw = await image.read()
        pil_image = Image.open(io.BytesIO(raw))
        predicted_sign, confidence, top_predictions = cnn.predict_sign(pil_image)
        answer, sources = rag.rag_answer(
            question=question.strip() or "Explain this sign.",
            predicted_sign=predicted_sign,
            top_k=int(top_k),
        )
        top_text = "\n".join(
            f"{i + 1}. {item['sign']}: {item['score']:.2f}%"
            for i, item in enumerate(top_predictions)
        )
        prediction_text = (
            f"Recognized sign: {predicted_sign}\n"
            f"CNN output score: {confidence:.2f}%\n\n"
            f"Top predictions:\n{top_text}"
        )
        return JSONResponse({"prediction": prediction_text, "answer": answer, "sources": sources})
    except Exception as exc:
        return JSONResponse({"prediction": f"Prediction error: {exc}", "answer": "", "sources": ""})


@app.get("/api/knowledge")
def api_get_knowledge() -> JSONResponse:
    return JSONResponse({"entries": rag.sign_knowledge})


@app.post("/api/knowledge")
async def api_add_knowledge(payload: dict) -> JSONResponse:
    try:
        status = rag.add_entry(
            sign=str(payload.get("sign", "")),
            meaning=str(payload.get("meaning", "")),
            description=str(payload.get("description", "")),
            example=str(payload.get("example", "")),
            notes=str(payload.get("notes", "")),
            save_to_csv=True,
        )
        return JSONResponse({"status": status})
    except Exception as exc:
        return JSONResponse({"status": f"Error: {exc}"}, status_code=400)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
