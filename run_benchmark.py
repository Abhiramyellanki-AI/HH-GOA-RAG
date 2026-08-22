import asyncio
import json
import os
import sys
import time
import numpy as np
from rag_pipeline import run_rag_pipeline, pipeline_instance

sys.stdout.reconfigure(encoding='utf-8')

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BENCHMARK_PATH = os.path.join(DATA_DIR, "benchmark_results.json")

SAMPLE_QUERIES = [
    "What is a mortgage loan?",
    "मॉर्गेज लोन क्या है?",
    "How does a credit score affect loan approval?",
    "क्रेडिट स्कोर लोन को कैसे प्रभावित करता है?",
    "What is the difference between fixed and floating interest rates?",
    "फिक्स्ड और फ्लोटिंग ब्याज दर में क्या अंतर है?",
    "What documents are needed for a home loan application?",
    "होम लोन के लिए कौन से दस्तावेज चाहिए?",
    "How to calculate EMI for personal loan?",
    "पर्सनल लोन की ईएमआई कैसे कैलकुलेट करें?",
    "What is collateral in banking?",
    "बैंक में कोलैटरल क्या होता है?",
    "What is interest rate compounding?",
    "ब्याज दर की कंपाउंडिंग क्या है?",
    "What is default on loan repayment?",
    "लोन रीपेमेंट में डिफ़ॉल्ट क्या है?",
    "What is the secret recipe for quantum teleportation?",
    "What is a high yield savings account?",
    "बचत खाता क्या है?",
    "What is inflation rate impact on savings?",
    "मुद्रास्फीति का बचत पर प्रभाव क्या है?",
    "How to transfer money electronically?",
    "इलेक्ट्रॉनिक मनी ट्रांसफर कैसे करें?",
    "What is debt consolidation?",
    "डेट कंसोलिडेशन क्या है?",
    "What is equity in financial terms?",
    "फाइनेंस में इक्विटी क्या है?",
    "What is a treasury bill?",
    "ट्रेजरी बिल क्या है?",
    "How to apply for tax deduction on loan interest?",
    "लोन ब्याज पर टैक्स छूट कैसे पाएं?",
    "What is liquidity in market trading?",
    "बाजार ट्रेडिंग में लिक्विडिटी क्या है?",
    "What is central bank reserve ratio?",
    "सेंट्रल बैंक रिजर्व रेशियो क्या है?",
    "What is prime lending rate?",
    "प्राइम लैंडिंग रेट क्या है?",
    "What is a balloon payment in loans?",
    "बालून पेमेंट क्या है?",
    "How does bankruptcy filing work?",
    "बैंकक्रप्सी फाइलिंग कैसे काम करती है?",
    "What is commercial paper in finance?",
    "फाइनेंस में कमर्शियल पेपर क्या है?"
]

async def run_benchmark_suite(num_queries: int = 35) -> dict:
    print(f"Starting RAG Latency Benchmark on {num_queries} queries...", flush=True)
    pipeline_instance.load()

    queries = SAMPLE_QUERIES[:num_queries]
    latencies = []
    retrieval_times = []
    generation_times = []
    guardrail_times = []

    print("Warming up pipeline...", flush=True)
    await run_rag_pipeline("Warmup query")

    for idx, q in enumerate(queries, 1):
        result = await run_rag_pipeline(q)
        lat = result.latency_ms
        latencies.append(lat)
        retrieval_times.append(result.latency_breakdown.retrieval_ms)
        generation_times.append(result.latency_breakdown.generation_ms)
        guardrail_times.append(result.latency_breakdown.guardrail_ms)
        print(f"[{idx}/{len(queries)}] Query: '{q[:30]}...' -> {lat:.1f} ms", flush=True)

    latencies_arr = np.array(latencies)
    ret_arr = np.array(retrieval_times)
    gen_arr = np.array(generation_times)
    guard_arr = np.array(guardrail_times)

    p50 = float(np.percentile(latencies_arr, 50))
    p70 = float(np.percentile(latencies_arr, 70))
    p100 = float(np.max(latencies_arr))

    summary = {
        "num_queries": len(queries),
        "target_ms": 200,
        "p50_ms": round(p50, 2),
        "p70_ms": round(p70, 2),
        "p100_ms": round(p100, 2),
        "avg_retrieval_ms": round(float(np.mean(ret_arr)), 2),
        "avg_generation_ms": round(float(np.mean(gen_arr)), 2),
        "avg_guardrail_ms": round(float(np.mean(guard_arr)), 2),
        "avg_total_ms": round(float(np.mean(latencies_arr)), 2),
        "timestamp": time.time()
    }

    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*50)
    print("LATENCY BENCHMARK RESULTS")
    print("="*50)
    print(f"Queries Tested: {summary['num_queries']}")
    print(f"Target Latency: <{summary['target_ms']} ms")
    print(f"P50 Latency   : {summary['p50_ms']} ms")
    print(f"P70 Latency   : {summary['p70_ms']} ms")
    print(f"P100 Latency  : {summary['p100_ms']} ms")
    print(f"Avg Retrieval : {summary['avg_retrieval_ms']} ms")
    print(f"Avg Generation: {summary['avg_generation_ms']} ms")
    print(f"Avg Guardrail : {summary['avg_guardrail_ms']} ms")
    print("="*50 + "\n")

    return summary

if __name__ == "__main__":
    asyncio.run(run_benchmark_suite(num_queries=35))
