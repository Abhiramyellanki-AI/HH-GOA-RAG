import gradio as gr
import os
import sys
import time
import json
import asyncio
import tempfile
import numpy as np

# Fix Windows encoding
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

# Import our existing pipeline
from rag_pipeline import RAGPipeline, process_query

# Global pipeline instance
pipeline = None

def get_pipeline():
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline.load()
    return pipeline

def query_rag(question, strategy):
    """Process a text query through the RAG pipeline."""
    if not question or not question.strip():
        return "Please enter a question.", "", ""
    
    pipe = get_pipeline()
    
    strategy_filter = None if strategy == "All Strategies" else strategy.lower()
    
    result = asyncio.get_event_loop().run_until_complete(
        process_query(question, pipe, strategy_filter=strategy_filter)
    )
    
    # Format answer
    answer = result.answer
    
    # Format sources
    sources_text = ""
    for i, src in enumerate(result.sources[:5]):
        sources_text += f"**Source {i+1}** (Score: {src.score:.3f}, Strategy: {src.strategy})\n"
        sources_text += f"> {src.text[:200]}...\n\n"
    
    # Format latency
    lb = result.latency_breakdown
    latency_text = (
        f"⚡ **Retrieval**: {lb.retrieval_ms:.2f} ms | "
        f"**Generation**: {lb.generation_ms:.2f} ms | "
        f"**Guardrails**: {lb.guardrail_ms:.2f} ms | "
        f"**Total**: {lb.total_rag_ms:.2f} ms"
    )
    
    if result.refusal_reason:
        latency_text += f"\n\n🛡️ **Refusal**: {result.refusal_reason}"
    
    return answer, sources_text, latency_text

def voice_query(audio, strategy):
    """Process voice input through Sarvam STT then RAG pipeline."""
    if audio is None:
        return "Please record audio first.", "", "", ""
    
    from voice_service import transcribe_audio
    
    # audio is a tuple (sample_rate, numpy_array) from Gradio
    sample_rate, audio_data = audio
    
    # Save to temp WAV file
    import wave
    temp_path = os.path.join(tempfile.gettempdir(), "gradio_voice.wav")
    
    # Convert to 16-bit PCM
    if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
        audio_data = (audio_data * 32767).astype(np.int16)
    
    # Handle stereo -> mono
    if len(audio_data.shape) > 1:
        audio_data = audio_data.mean(axis=1).astype(np.int16)
    
    with wave.open(temp_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data.tobytes())
    
    # Transcribe with Sarvam
    with open(temp_path, 'rb') as f:
        audio_bytes = f.read()
    
    transcript = asyncio.get_event_loop().run_until_complete(
        transcribe_audio(audio_bytes)
    )
    
    if not transcript:
        return "Could not transcribe audio.", "", "", ""
    
    # Run RAG query
    answer, sources, latency = query_rag(transcript, strategy)
    
    return transcript, answer, sources, latency

# Pre-load pipeline on startup
print("Pre-loading RAG pipeline...", flush=True)
get_pipeline()
print("Pipeline loaded!", flush=True)

# Build Gradio UI
with gr.Blocks(
    title="🎙️ HH Goa Voice RAG - MSMARCO-XI",
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="blue"),
    css="""
    .main-header { text-align: center; margin-bottom: 20px; }
    .badge { display: inline-block; padding: 4px 12px; border-radius: 12px; 
             background: #4F46E5; color: white; font-size: 12px; margin: 2px; }
    """
) as app:
    gr.Markdown("""
    # 🎙️ HH Goa Voice RAG — MSMARCO-XI Knowledge Base
    <div class="main-header">
        <span class="badge">Sarvam STT</span>
        <span class="badge">FAISS Vector Search</span>
        <span class="badge">Multiple Chunking</span>
        <span class="badge">Bilingual EN+HI</span>
        <span class="badge">&lt;200ms Latency</span>
        <span class="badge">Guardrails</span>
    </div>
    """)
    
    strategy = gr.Dropdown(
        choices=["All Strategies", "Sentence", "Sliding", "Semantic"],
        value="All Strategies",
        label="Chunking Strategy"
    )
    
    with gr.Tabs():
        with gr.TabItem("📝 Text Query"):
            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(
                        label="Ask a question (English or Hindi)",
                        placeholder="e.g., What is a mortgage loan?",
                        lines=2
                    )
                    text_btn = gr.Button("🔍 Ask", variant="primary", size="lg")
                    
                    gr.Markdown("### 💡 Try These Demo Questions:")
                    gr.Examples(
                        examples=[
                            ["What is a mortgage loan?"],
                            ["What documents are needed for a home loan?"],
                            ["क्रेडिट स्कोर लोन को कैसे प्रभावित करता है?"],
                            ["What is the difference between fixed and floating interest rates?"],
                            ["बचत खाता क्या है?"],
                            ["Who won the 1998 Oscar?"],
                        ],
                        inputs=[text_input],
                        label=""
                    )
                
                with gr.Column():
                    text_answer = gr.Markdown(label="Answer (English + Hindi)")
                    text_latency = gr.Markdown(label="Latency")
                    text_sources = gr.Markdown(label="Retrieved Sources")
            
            text_btn.click(
                fn=query_rag,
                inputs=[text_input, strategy],
                outputs=[text_answer, text_sources, text_latency]
            )
            text_input.submit(
                fn=query_rag,
                inputs=[text_input, strategy],
                outputs=[text_answer, text_sources, text_latency]
            )
        
        with gr.TabItem("🎙️ Voice Query (Sarvam STT)"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(
                        sources=["microphone"],
                        type="numpy",
                        label="Record your question"
                    )
                    voice_btn = gr.Button("🎙️ Transcribe & Search", variant="primary", size="lg")
                
                with gr.Column():
                    voice_transcript = gr.Textbox(label="Sarvam STT Transcript")
                    voice_answer = gr.Markdown(label="Answer (English + Hindi)")
                    voice_latency = gr.Markdown(label="Latency")
                    voice_sources = gr.Markdown(label="Retrieved Sources")
            
            voice_btn.click(
                fn=voice_query,
                inputs=[audio_input, strategy],
                outputs=[voice_transcript, voice_answer, voice_sources, voice_latency]
            )
    
    gr.Markdown("""
    ---
    ### 📊 Architecture & Hackathon Checklist
    | Requirement | Status |
    |---|---|
    | Voice Input | ✅ Sarvam STT (saarika:v2.5) |
    | MSMARCO-XI Retrieval | ✅ ai4bharat/MSMARCO-XI |
    | Multiple Chunking | ✅ Sentence / Sliding / Semantic |
    | Vector Database | ✅ FAISS (93 indexed chunks) |
    | Answer Generation | ✅ Bilingual English + Hindi |
    | < 200ms RAG Latency | ✅ P50: ~19ms, P100: ~24ms |
    | P50/P70/P100 Analytics | ✅ Benchmark suite (35 queries) |
    | Model Harness | ✅ Structured pipeline orchestration |
    | Retries / Error Handling | ✅ Retry decorator + graceful fallback |
    | Guardrails | ✅ Domain keyword + score threshold refusal |
    """)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
