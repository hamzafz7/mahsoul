# Agri RAG (Potato/Grape/Tomato)

This is a small **RAG system + FastAPI** that:
- Indexes your JSON knowledge files (`grape.json`, `tomato.json`, `potato.json`) into a persistent **Chroma** vector DB
- Answers user questions with retrieval + an LLM (`/query`)
- Accepts an image + optional lat/long and asks an LLM to produce a **JSON disease assessment** (`/diagnose-image`)
- Pulls **live weather (Open-Meteo)** + **soil (SoilGrids)** for a lat/long and asks an LLM for a risk assessment (`/risk`)

## Security note (important)

Do **not** paste API keys in chat or commit them in code. Put them in `.env` as `OPENAI_API_KEY=...`.

## Setup (Windows / PowerShell)

```powershell
cd C:\Users\LENOVO\rag_agri
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
notepad .env
```

Set `OPENAI_API_KEY` in `.env`.

## Build the index

```powershell
cd C:\Users\LENOVO\rag_agri
.\.venv\Scripts\Activate.ps1
python .\scripts\build_index.py
```

Or via API:

```powershell
curl -X POST http://127.0.0.1:8000/index/rebuild
```

## Run the API

```powershell
uvicorn app.main:app --reload --port 8000
```

Open docs: `http://127.0.0.1:8000/docs`

## Example requests

### RAG query

```powershell
curl -X POST http://127.0.0.1:8000/query `
  -H "Content-Type: application/json" `
  -d '{\"query\":\"What are symptoms of late blight in potato?\",\"k\":5}'
```

### Risk by lat/lon

```powershell
curl -X POST http://127.0.0.1:8000/risk `
  -H "Content-Type: application/json" `
  -d '{\"crop\":\"potato\",\"lat\":36.2,\"lon\":37.1}'
```

### Diagnose image (multipart)

```powershell
curl -X POST http://127.0.0.1:8000/diagnose-image `
  -F "crop=tomato" `
  -F "lat=36.2" `
  -F "lon=37.1" `
  -F "notes=Leaves have yellow spots and white powder under leaf" `
  -F "image=@C:\\path\\to\\leaf.jpg"
```

