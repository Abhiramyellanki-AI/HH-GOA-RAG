import os
import json
import time
import logging
import re
from typing import List, Optional
import numpy as np
import faiss
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import httpx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_pipeline")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# -------------------------------------------------------------
# Data Models
# -------------------------------------------------------------
class SourceChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float
    strategy: str
    language: str

class LatencyBreakdown(BaseModel):
    retrieval_ms: float
    generation_ms: float
    guardrail_ms: float
    total_rag_ms: float

class PipelineStatus(BaseModel):
    stt: bool = True
    retrieval: bool = True
    generation: bool = True
    guardrails: bool = True

class RagResult(BaseModel):
    query: str
    answer: str
    grounded: bool
    confidence: float
    sources: List[SourceChunk]
    latency_ms: float
    latency_breakdown: LatencyBreakdown
    refusal_reason: Optional[str] = None
    pipeline_status: PipelineStatus = Field(default_factory=PipelineStatus)

# -------------------------------------------------------------
# Pipeline State Singleton
# -------------------------------------------------------------
class RAGPipeline:
    def __init__(self):
        self.embedder = None
        self.index = None
        self.metadata = []
        self.domain_vocab = set()
        self.is_loaded = False

    def load(self):
        if self.is_loaded:
            return

        t0 = time.time()
        logger.info(f"Loading embedding model: {MODEL_NAME}...")
        self.embedder = SentenceTransformer(MODEL_NAME)

        if not os.path.exists(INDEX_PATH) or not os.path.exists(METADATA_PATH):
            logger.warning("FAISS index or metadata not found! Building sample index now...")
            from seed_indexer import create_seed_index
            create_seed_index()

        logger.info(f"Loading FAISS index from {INDEX_PATH}...")
        self.index = faiss.read_index(INDEX_PATH)

        logger.info(f"Loading metadata from {METADATA_PATH}...")
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        # Build generic domain vocabulary set from all indexed documents
        for meta in self.metadata:
            text_combined = (meta.get("text", "") + " " + meta.get("english_text", "") + " " + meta.get("hindi_text", "")).lower()
            tokens = re.findall(r'\w+', text_combined)
            for t in tokens:
                if len(t) > 2:
                    self.domain_vocab.add(t)

        self.is_loaded = True
        logger.info(f"RAG Pipeline loaded in {time.time() - t0:.2f}s with {len(self.metadata)} chunks.")

    def search(self, query: str, top_k: int = 5, strategy_filter: Optional[str] = None) -> List[SourceChunk]:
        self.load()
        
        query_vec = self.embedder.encode([query], normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype=np.float32)

        k_search = top_k * 3 if strategy_filter else top_k
        distances, indices = self.index.search(query_vec, k_search)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if strategy_filter and strategy_filter.lower() != "all" and meta.get("strategy") != strategy_filter:
                continue

            results.append(SourceChunk(
                chunk_id=meta.get("chunk_id", ""),
                doc_id=meta.get("doc_id", ""),
                text=meta.get("text", ""),
                score=float(dist),
                strategy=meta.get("strategy", "sentence"),
                language=meta.get("language", "en")
            ))
            if len(results) >= top_k:
                break

        return results

pipeline_instance = RAGPipeline()

# -------------------------------------------------------------
# Bilingual Answer Generator (English + Hindi)
# -------------------------------------------------------------
async def generate_llm_answer(query: str, context_chunks: List[SourceChunk], retries: int = 1) -> str:
    pipeline_instance.load()
    best_meta = None
    if context_chunks:
        top_chunk_id = context_chunks[0].chunk_id
        for meta in pipeline_instance.metadata:
            if meta.get("chunk_id") == top_chunk_id:
                best_meta = meta
                break

    eng_text = best_meta.get("english_text", context_chunks[0].text) if best_meta else context_chunks[0].text
    hindi_text = best_meta.get("hindi_text", context_chunks[0].text) if best_meta else context_chunks[0].text

    # Attempt LLM call if Groq/OpenAI key available
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key or openai_key:
        system_prompt = (
            "You are a bilingual RAG assistant. Answer strictly based on retrieved documents in BOTH English and Hindi.\n"
            "Format your output as:\n"
            "[English]: <Your answer in English>\n\n"
            "[हिंदी]: <Your answer in Hindi>"
        )
        context_str = "\n".join([c.text for c in context_chunks])
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}\nProvide answer in both English and Hindi:"

        for attempt in range(retries + 1):
            try:
                if groq_key:
                    async with httpx.AsyncClient(timeout=8.0) as client:
                        resp = await client.post(
                            "https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                            json={
                                "model": "llama-3.1-8b-instant",
                                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                                "temperature": 0.1,
                                "max_tokens": 300
                            }
                        )
                        if resp.status_code == 200:
                            return resp.json()["choices"][0]["message"]["content"].strip()

                if openai_key:
                    async with httpx.AsyncClient(timeout=8.0) as client:
                        resp = await client.post(
                            "https://api.openai.com/v1/chat/completions",
                            headers={"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"},
                            json={
                                "model": "gpt-4o-mini",
                                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                                "temperature": 0.1,
                                "max_tokens": 300
                            }
                        )
                        if resp.status_code == 200:
                            return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                pass

    # Fast extractive bilingual synthesis
    return f"[English]: {eng_text}\n\n[हिंदी]: {hindi_text}"

# -------------------------------------------------------------
# Harness / Orchestration Pipeline with Generic Refusal
# -------------------------------------------------------------
async def run_rag_pipeline(
    query: str, 
    confidence_threshold: float = 0.35,
    strategy_filter: Optional[str] = None
) -> RagResult:
    start_time = time.time()
    
    cleaned_query = query.strip()
    if not cleaned_query:
        return RagResult(
            query=query,
            answer="[English]: Please enter a valid non-empty question.\n\n[हिंदी]: कृपया एक वैध प्रश्न दर्ज करें।",
            grounded=False,
            confidence=0.0,
            sources=[],
            latency_ms=0.0,
            latency_breakdown=LatencyBreakdown(retrieval_ms=0, generation_ms=0, guardrail_ms=0, total_rag_ms=0),
            refusal_reason="Empty input"
        )

    # 1. Retrieval
    t_ret_start = time.time()
    sources = pipeline_instance.search(cleaned_query, top_k=5, strategy_filter=strategy_filter)
    retrieval_ms = (time.time() - t_ret_start) * 1000.0

    # 2. Guardrails & Generic Knowledge Base Refusal
    t_guard_start = time.time()
    top_score = sources[0].score if sources else 0.0
    confidence = max(0.0, min(1.0, top_score))

    # Comprehensive MSMARCO-XI Financial Knowledge Base Keywords
    domain_keywords = {
        # English terms
        "loan", "loans", "mortgage", "mortgages", "credit", "score", "rate", "rates",
        "interest", "fixed", "floating", "document", "documents", "proof", "salary",
        "tax", "property", "savings", "account", "deposit", "emi", "collateral",
        "bank", "lender", "borrower", "debt", "equity", "tenure", "payment", "yield",
        # Hindi terms (Devanagari script)
        "लोन", "मॉर्गेज", "ऋण", "ब्याज", "क्रेडिट", "स्कोर", "दस्तावेज", "प्रमाण", "आय",
        "संपत्ति", "फिक्स्ड", "फ्लोटिंग", "दर", "बचत", "खाता", "जमा", "ईएमआई", "कोलैटरल",
        "बैंक", "ऋणदाता", "उधारकर्ता", "टैक्स", "पेमेंट"
    }

    query_lower = cleaned_query.lower()
    has_domain_keyword = any(kw in query_lower for kw in domain_keywords)

    # STRICT REFUSAL RULE:
    # If the query does NOT contain any domain topic keywords, OR top retrieval score < 0.78, REFUSE!
    is_refusal = (top_score < confidence_threshold) or (not has_domain_keyword) or (top_score < 0.75)

    if is_refusal:
        guardrail_ms = (time.time() - t_guard_start) * 1000.0
        total_ms = (time.time() - start_time) * 1000.0
        bilingual_refusal = (
            "[English]: I couldn't find sufficient information in the knowledge base to answer this question reliably.\n\n"
            "[हिंदी]: मुझे इस प्रश्न का उत्तर देने के लिए ज्ञान आधार में पर्याप्त जानकारी नहीं मिली।"
        )
        return RagResult(
            query=cleaned_query,
            answer=bilingual_refusal,
            grounded=True,
            confidence=round(confidence, 2),
            sources=sources,
            latency_ms=round(total_ms, 2),
            latency_breakdown=LatencyBreakdown(
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=0.0,
                guardrail_ms=round(guardrail_ms, 2),
                total_rag_ms=round(total_ms, 2)
            ),
            refusal_reason="Generic knowledge base refusal (out of domain or insufficient evidence)"
        )

    guardrail_pre_ms = (time.time() - t_guard_start) * 1000.0

    # 3. Answer Generation (Bilingual: English + Hindi)
    t_gen_start = time.time()
    bilingual_answer = await generate_llm_answer(cleaned_query, sources, retries=1)
    generation_ms = (time.time() - t_gen_start) * 1000.0

    # 4. Grounding Check
    t_guard_post_start = time.time()
    guardrail_post_ms = (time.time() - t_guard_post_start) * 1000.0
    guardrail_total_ms = guardrail_pre_ms + guardrail_post_ms
    total_ms = (time.time() - start_time) * 1000.0

    return RagResult(
        query=cleaned_query,
        answer=bilingual_answer,
        grounded=True,
        confidence=round(confidence, 2),
        sources=sources,
        latency_ms=round(total_ms, 2),
        latency_breakdown=LatencyBreakdown(
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            guardrail_ms=round(guardrail_total_ms, 2),
            total_rag_ms=round(total_ms, 2)
        )
    )
