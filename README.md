# 🧠 NeuroAI FastAPI Inference Microservices

High-performance, asynchronous AI inference microservice layer designed to handle heavy request loads across Text (LLMs), Computer Vision, Speech/Audio, OCR Document Scanning, and Vector Embeddings.

---

## 🏗️ Architecture Role

```

Client / Dashboard ──► MERN Gateway (:5000) ──► FastAPI Microservices (:8000) ──► AI Models
                      (Auth, Rate Limit,       (High-concurrency Async,
                       Credit Metering)         ThreadPool Offload, SSE)
```

1. **MERN Gateway (Node.js/Express @ :5000):** Validates API keys, enforces Redis sliding-window rate limits, deducts client credit quotas, and records telemetry.
2. **FastAPI Microservices (Python @ :8000):** Executes heavy model inference offloaded to worker threads with connection pooling and memory safety throttles.
3. **Internal Security:** Requires `X-Internal-Token: <SECRET>` so only vetted requests from the MERN Gateway are processed.

---

## 📁 Folder Structure

```text
fastapi_backend/
├── app/
│   ├── main.py                     # App factory, lifespan, global error handling
│   ├── core/
│   │   ├── config.py               # Pydantic BaseSettings, env parsing
│   │   ├── security.py             # Internal secret token verification
│   │   ├── lifespan.py             # Model pre-warming, connection pooling, concurrency semaphore
│   │   └── logger.py               # Structured logging
│   ├── api/
│   │   ├── router.py               # Master API router
│   │   └── v1/endpoints/
│   │       ├── health.py           # Hardware telemetry (RAM/CPU/GPU) & model readiness
│   │       ├── llm.py              # Chat completion & SSE streaming
│   │       ├── vision.py           # rembg background removal & face detection
│   │       ├── audio.py            # Whisper STT & speech synthesis
│   │       ├── ocr.py              # Document OCR text extraction
│   │       └── nlp.py              # Sentence-Transformers vector embeddings
│   ├── services/                   # AI inference engines (with async thread-pool offloading)
│   ├── schemas/                    # Pydantic data models & request/response validation
│   └── utils/                      # Base64 image/audio codecs & resizing guards
├── models_cache/                   # Cached ONNX/PyTorch model weights
├── tests/                          # Pytest integration test suite
├── Dockerfile                      # Production multi-stage Docker container
└── requirements.txt                # Python dependencies
```

---

## 🚀 Quick Start (Local Setup)

### 1. Prerequisites
- Python 3.10+
- (Optional) [Ollama](https://ollama.com/) for local LLM execution (`ollama run qwen2.5:7b`)

### 2. Setup Virtual Environment
```bash
cd fastapi_backend
python -m venv venv

# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# Linux / macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp .env.example .env
```

### 5. Start the Server
```bash
# Development (with auto-reload):
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Production (with 4 worker processes):
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

API Documentation will be live at: `http://localhost:8000/docs`

---

## 🧪 Running Automated Tests

```bash
pytest tests/ -v
```

---

## 🔒 Connecting to MERN Backend

In your `backend/.env` file:
```ini
FASTAPI_LLM_URL=http://localhost:8000/api/v1
FASTAPI_INTERNAL_SECRET=neuroai_internal_microservice_secret_2026
```

The MERN API Gateway will automatically route authenticated client requests to this FastAPI microservice, gracefully falling back to simulated inference if the microservice is temporarily offline.
