# Behavioral Profiling Chatbot

A Flask-based behavioral profiling chatbot that combines:
- A trained DeBERTa classifier for behavioral marker detection
- Pattern-based crisis signal detection
- RAG over local PDF knowledge sources
- LLM-guided conversational response generation (via Ollama)

This repository is structured for portfolio/GitHub presentation and local reproducibility.

## Tech Stack
- Python 3.10+
- PyTorch + Transformers
- LangChain + Chroma
- Flask
- Ollama (for local LLM inference)

## Project Screenshots
### System Architecture
![System Architecture](images/flowchart.png)

### Chat Interface
![Chat Interface](images/Chatbot.png)

### Analysis Result
![Analysis Result](images/Result.png)

### Generated Report
![Report View 1](images/Report_1.png)
![Report View 2](images/Report_2.png)

## Project Structure
```
.
├── integrated_behavioral_chatbot.py  # Main Flask app and integrated pipeline
├── templates/                        # Frontend template(s)
├── static/                           # Static assets
├── images/                           # README screenshots
├── config.json                       # Runtime configuration
├── requirements.txt                  # Python dependencies
├── knowledge_base/                   # Generated vector store (gitignored)
├── logs/                             # Runtime logs (gitignored)
└── pdfs/                             # Local source PDFs (gitignored)
```

## Prerequisites
1. Python 3.10 or newer
2. Ollama installed and running
3. Ollama model pulled locally:
   ```bash
   ollama pull llama3.2:latest
   ```
4. Trained model file available locally (default path in `config.json`):
   - `week3_fixed_transformer.pt`

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration
Primary runtime config is in `config.json`.

You can override common values with environment variables:
- `CHATBOT_CONFIG_PATH`
- `DEBERTA_MODEL_PATH`
- `OLLAMA_MODEL`
- `FLASK_HOST`
- `FLASK_PORT`
- `FLASK_DEBUG`
- `FLASK_SECRET_KEY`

## Run
```bash
python integrated_behavioral_chatbot.py
```

By default, the app starts from values in `config.json`.

## Notes for GitHub
- Large model binaries and local datasets are intentionally excluded via `.gitignore`.
- Keep personal/sensitive source PDFs out of version control.
- For deployment, set `FLASK_SECRET_KEY` to a strong secret.

## Disclaimer
This project is for educational/research prototyping and is not a substitute for clinical diagnosis, crisis intervention services, or licensed professional care.
