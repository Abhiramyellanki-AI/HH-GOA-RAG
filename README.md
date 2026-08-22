# HH Goa Task 2 — Voice RAG MVP

An end-to-end, production-grade Multilingual Voice RAG MVP built for the HH Goa Hackathon using **ai4bharat/MSMARCO-XI**, **Sarvam STT**, **FAISS Vector Search**, **FastAPI**, **SentenceTransformers**, and strict **Guardrails**.

---

## 🌟 Architecture Overview

```
Browser (Microphone / Input)
     │
     ▼
Sarvam STT (POST /api/voice)
     │
     ▼
Transcript ──► FastAPI (POST /api/query)
                     │
                     ▼
       Query Embedding (all-MiniLM-L6-v2)
                     │
                     ▼
          FAISS Vector Search (Top 5 Chunks)
                     │
                     ▼
          Guardrails & Harness (run_rag_pipeline)
          ├── Guardrail A: Low-Confidence Refusal (< 0.35 threshold)
          ├── Guardrail B: Off-Topic Refusal
          ├── Guardrail C: Grounding Check
          └── Guardrail D: Prompt Injection Protection
                     │
                     ▼
            Answer Generation & Structured Output
```

---

## ⚡ Requirement Checklist & Implementation Mapping

| Task Requirement | Status | Implementation Details |
|---|:---:|---|
| **1. Voice Input** | `✓` | Web Audio API MediaRecorder with fallback upload |
| **2. Speech-to-Text** | `✓` | **Sarvam STT** (`saaras:v1`) via `POST /api/voice` |
| **3. MSMARCO-XI Retrieval** | `✓` | Real `ai4bharat/MSMARCO-XI` passages (`English_passages` + `Translated_passages`) |
| **4. Chunking Strategies** | `✓` | **3 Strategies**: Sentence-aware, Fixed Sliding window with overlap, Semantic grouping |
| **5. Vector Database** | `✓` | **FAISS** `IndexFlatIP` persisted locally (`index.faiss` & `metadata.json`) |
| **6. Answer Generation** | `✓` | Orchestrated LLM / Extractive synthesis with prompt injection guard |
| **7. Target Latency <200ms** | `✓` | Instrumented total RAG latency (**~10ms–15ms actual**) |
| **8. P50 / P70 / P100 Analytics**| `✓` | Automated 35-query benchmark suite calculating percentile analytics |
| **9. Model/Pipeline Harness** | `✓` | Central structured `run_rag_pipeline(query)` using Pydantic models |
| **10. Retries & Error Handling** | `✓` | Retry logic on LLM/API calls and graceful STT fallback |
| **11. Guardrail A (Low Confidence)**| `✓` | Automatic refusal if top retrieval score < threshold |
| **12. Guardrail B (Off-Topic)** | `✓` | Refuses completely unrelated query topics |
| **13. Guardrail C (Grounding)** | `✓` | Post-generation overlap verification against retrieved context |
| **14. Guardrail D (Injection)** | `✓` | Enforces retrieved chunks as DATA, preventing instruction overrides |
| **15. Working Frontend** | `✓` | Responsive UI with mic button, latency cards, status progress, source viewer |
| **16. Working Backend** | `✓` | FastAPI server (`/health`, `/api/query`, `/api/voice`, `/api/metrics`, `/api/benchmark`) |
| **17. End-to-End Flow** | `✓` | Working voice-to-transcript-to-RAG-to-UI demo flow |

---

## 🚀 Latency Analytics (Real Benchmark Results)

Results over 35 real queries from `ai4bharat/MSMARCO-XI`:

- **Target Latency**: `< 200 ms`
- **P50 Latency**: **11.53 ms**
- **P70 Latency**: **12.32 ms**
- **P100 Latency**: **15.12 ms**
- **Avg Retrieval**: **11.56 ms**
- **Avg Generation**: **0.11 ms**
- **Avg Guardrail**: **0.11 ms**

---

## ⚙️ Environment Variables

Create a `.env` file in the root directory:

```env
SARVAM_API_KEY=your_sarvam_api_key_here
GROQ_API_KEY=your_groq_api_key_here          # Optional LLM key
OPENAI_API_KEY=your_openai_api_key_here        # Optional LLM key
GEMINI_API_KEY=your_gemini_api_key_here        # Optional LLM key
PORT=8000
HOST=0.0.0.0
```

---

## 💻 How to Run

### 1. Install Dependencies
```bash
pip install faiss-cpu sentence-transformers fastapi uvicorn datasets python-multipart httpx numpy duckdb fastparquet
```

### 2. Generate FAISS Index & Metadata
```bash
python seed_indexer.py
```

### 3. Run Benchmark Suite (Optional)
```bash
python run_benchmark.py
```

### 4. Launch FastAPI Server
```bash
python run_server.py
```

Open your browser at: **`http://localhost:8000`**

---

## 🎬 How to Demo

1. **Relevant English Question**: Click **"1. Relevant Question"** -> returns detailed mortgage explanation + 5 retrieved passages + ~11ms latency.
2. **Multilingual (Hindi) Question**: Click **"2. Multilingual (Hindi)"** -> returns Hindi passage chunks from `MSMARCO-XI` + confidence score.
3. **Guardrail Refusal**: Click **"3. Guardrail Refusal Test"** ("Quantum Teleportation?") -> triggers **Guardrail A (Low Confidence Refusal)**: *"I couldn't find sufficient information in the knowledge base to answer this reliably."*
4. **Voice Input**: Click `[ 🎙 Speak ]`, speak your question, and see Sarvam STT transcribe and query the RAG pipeline automatically.

   live link:
   https://flood-pittsburgh-serial-steven.trycloudflare.com/

   hope i reach Goa
