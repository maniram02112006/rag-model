---
title: ISL RAG & CNN AI Assistant
emoji: 🤟
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Indian Sign Language (ISL) – RAG & CNN AI Assistant

Local & Dockerized Python implementation based on `ISL_CNN_RAG_AI_Assistant_(1).ipynb`.

## Project Structure

- `data/isl_knowledge.csv` — ISL knowledge base (`id, sign, meaning, description, example, notes`).
- `src/rag_engine.py` — `sentence-transformers/all-MiniLM-L6-v2` + FAISS (`IndexFlatIP`) + `google/flan-t5-small` RAG pipeline.
- `src/cnn_predictor.py` — Optional Keras `.h5` CNN image classifier (for image-based sign prediction).
- `app.py` — FastAPI web UI with **Text RAG Q&A**, **CNN + RAG Image Prediction**, and **Knowledge Base** management.
- `cli.py` — Command-line interface for querying the RAG assistant.
- `Dockerfile` — Ready for Hugging Face Spaces (`sdk: docker`, port `7860`).
- `models/` — Place your `sign_language_model.h5` and `class_names.json` here if using the CNN classifier.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

## Deploy to Hugging Face Spaces

1. Create a Hugging Face **Write** token at https://huggingface.co/settings/tokens
2. Log in from your terminal:
   ```powershell
   .\.venv\Scripts\hf.exe auth login
   ```
3. Push this folder to a new Docker Space (replace `YOUR_USERNAME` and `isl-rag-assistant`):
   ```powershell
   .\.venv\Scripts\python.exe -c "from huggingface_hub import HfApi; api = HfApi(); api.create_repo('YOUR_USERNAME/isl-rag-assistant', repo_type='space', space_sdk='docker', exist_ok=True); api.upload_folder(folder_path='.', repo_id='YOUR_USERNAME/isl-rag-assistant', repo_type='space', ignore_patterns=['.venv/**', '__pycache__/**'])"
   ```
