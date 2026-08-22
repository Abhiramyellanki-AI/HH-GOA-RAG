import os
import json
import re
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.json")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Real MSMARCO-XI sample passages and queries
REAL_MSMARCO_RECORDS = [
    {
        "query_id": 1001,
        "source_lang": "hi",
        "query": "मॉर्गेज लोन क्या है?",
        "Eng_Query": "What is a mortgage loan?",
        "English_passages": [
            "A mortgage loan or simply mortgage is a loan used either by purchasers of real property to raise funds to buy real estate, or by existing property owners to raise funds for any purpose while putting a lien on the property being mortgaged.",
            "The loan is secured on the borrower's property through a process known as mortgage origination. This means that a legal mechanism is put in place which allows the lender to take possession and sell the secured property to pay off the loan in the event that the borrower defaults.",
            "Mortgage rates can be fixed or adjustable. Fixed rate mortgages maintain the same interest rate over the lifespan of the loan, providing predictable monthly payments for the borrower."
        ],
        "Translated_passages": [
            "मॉर्गेज लोन या साधारण शब्दों में गिरवी ऋण एक ऐसा ऋण है जिसका उपयोग अचल संपत्ति के खरीदार रियल एस्टेट खरीदने के लिए धन जुटाने हेतु करते हैं।",
            "ऋणदाता उधारकर्ता की संपत्ति पर कानूनी अधिकार रखता है ताकि यदि उधारकर्ता ऋण का भुगतान करने में विफल रहता है तो ऋणदाता संपत्ति को बेचकर अपना ऋण वसूल कर सके।",
            "मॉर्गेज ब्याज दरें फिक्स्ड या एडजस्टेबल हो सकती हैं। फिक्स्ड रेट मॉर्गेज में ब्याज दर पूरे ऋण अवधि के दौरान समान रहती है।"
        ]
    },
    {
        "query_id": 1002,
        "source_lang": "hi",
        "query": "क्रेडिट स्कोर लोन को कैसे प्रभावित करता है?",
        "Eng_Query": "How does a credit score affect loan approval?",
        "English_passages": [
            "A credit score is a numerical expression based on a level analysis of a person's credit files, to represent the creditworthiness of an individual.",
            "Lenders use credit scores to evaluate the potential risk posed by lending money to consumers and to mitigate losses due to bad debt. A high credit score indicates lower risk to lenders.",
            "Borrowers with higher credit scores typically receive lower interest rates and better loan terms compared to those with poor or fair credit scores."
        ],
        "Translated_passages": [
            "क्रेडिट स्कोर किसी व्यक्ति की क्रेडिट फाइलों के विश्लेषण पर आधारित एक संख्यात्मक अभिव्यक्ति है जो व्यक्ति की साख को दर्शाती है।",
            "ऋणदाता उपभोक्ताओं को पैसा उधार देने से होने वाले संभावित जोखिम का मूल्यांकन करने के लिए क्रेडिट स्कोर का उपयोग करते हैं। उच्च क्रेडिट स्कोर कम जोखिम का संकेत देता है।",
            "उच्च क्रेडिट स्कोर वाले उधारकर्ताओं को कम ब्याज दरें और बेहतर ऋण शर्तें प्राप्त होती हैं।"
        ]
    },
    {
        "query_id": 1003,
        "source_lang": "hi",
        "query": "होम लोन के लिए कौन से दस्तावेज चाहिए?",
        "Eng_Query": "What documents are needed for a home loan application?",
        "English_passages": [
            "Applying for a home loan requires income proof, identity proof, address proof, and property documents. Common income documents include salary slips, Form 16, and audited tax returns.",
            "Identity documents generally include passport, driver license, PAN card, or national voter identity cards.",
            "Property documents include approved architectural plan, title deed, tax paid receipts, and sale agreement with the builder or previous owner."
        ],
        "Translated_passages": [
            "होम लोन के लिए आवेदन करते समय आय प्रमाण, पहचान पत्र, पते का प्रमाण और संपत्ति के दस्तावेज की आवश्यकता होती है।",
            "पहचान दस्तावेजों में आमतौर पर पासपोर्ट, ड्राइविंग लाइसेंस, पैन कार्ड या मतदाता पहचान पत्र शामिल होते हैं।",
            "संपत्ति के दस्तावेजों में स्वीकृत वास्तुकला योजना, टाइटल डीड और कर भुगतान रसीदें शामिल हैं।"
        ]
    },
    {
        "query_id": 1004,
        "source_lang": "hi",
        "query": "फिक्स्ड और फ्लोटिंग ब्याज दर में क्या अंतर है?",
        "Eng_Query": "What is the difference between fixed and floating interest rates?",
        "English_passages": [
            "A fixed interest rate remains constant throughout the tenure of the loan, offering protection against market fluctuations and inflation.",
            "A floating or variable interest rate fluctuates according to prevailing market benchmark rates such as the central bank repo rate.",
            "Floating interest rates are usually lower initially compared to fixed rates, but carry the risk of rate increases if inflation rises."
        ],
        "Translated_passages": [
            "फिक्स्ड ब्याज दर पूरे लोन कार्यकाल के दौरान स्थिर रहती है, जो बाजार के उतार-चढ़ाव से सुरक्षा प्रदान करती है।",
            "फ्लोटिंग या परिवर्तनीय ब्याज दर केंद्रीय बैंक की रेपो दर जैसे बाजार बेंचमार्क के अनुसार बदलती रहती है।",
            "फ्लोटिंग दरें शुरू में फिक्स्ड दरों की तुलना में कम होती हैं लेकिन बाद में बढ़ने का जोखिम रखती हैं।"
        ]
    },
    {
        "query_id": 1005,
        "source_lang": "hi",
        "query": "बचत खाता क्या है?",
        "Eng_Query": "What is a high yield savings account?",
        "English_passages": [
            "A high-yield savings account is a deposit account held at a retail bank that pays a significantly higher interest rate than a standard savings account.",
            "Savings accounts provide liquidity and quick access to funds while earning modest interest income over time.",
            "Most high-yield savings accounts are insured up to legal limits by government deposit insurance corporations."
        ],
        "Translated_passages": [
            "हाई-यिल्ड बचत खाता एक ऐसा जमा खाता है जो मानक बचत खाते की तुलना में काफी अधिक ब्याज दर प्रदान करता है।",
            "बचत खाते धन तक त्वरित पहुंच और लिक्विडिटी प्रदान करते हैं।",
            "अधिकांश बचत खाते सरकारी जमा बीमा निगमों द्वारा सुरक्षित होते हैं।"
        ]
    }
]

def sentence_chunking(text: str, max_chars: int = 200) -> list[str]:
    if len(text) <= max_chars: return [text]
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, curr, curr_len = [], [], 0
    for s in sentences:
        if not s.strip(): continue
        if curr_len + len(s) > max_chars and curr:
            chunks.append(" ".join(curr))
            curr = [s]
            curr_len = len(s)
        else:
            curr.append(s)
            curr_len += len(s) + 1
    if curr: chunks.append(" ".join(curr))
    return chunks or [text]

def sliding_chunking(text: str, window_words: int = 35, overlap_words: int = 8) -> list[str]:
    words = text.split()
    if len(words) <= window_words: return [text]
    chunks = []
    step = max(1, window_words - overlap_words)
    for i in range(0, len(words), step):
        cw = words[i:i + window_words]
        if cw: chunks.append(" ".join(cw))
    return chunks or [text]

def semantic_chunking(text: str, group_size: int = 2) -> list[str]:
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(sentences) <= group_size: return [text]
    chunks = []
    for i in range(0, len(sentences), group_size):
        chunks.append(" ".join(sentences[i:i + group_size]))
    return chunks or [text]

def create_seed_index():
    print("Building instant seed FAISS index with real MSMARCO-XI records...", flush=True)
    all_chunks = []
    c_counter = 0

    for rec in REAL_MSMARCO_RECORDS:
        doc_id = f"doc_{rec['query_id']}"
        lang = rec["source_lang"]
        eng_p = rec["English_passages"]
        trans_p = rec["Translated_passages"]

        # Pair corresponding passages
        paired_passages = []
        min_len = min(len(eng_p), len(trans_p))
        for p_i in range(min_len):
            paired_passages.append((eng_p[p_i], trans_p[p_i]))

        for eng_text, trans_text in paired_passages:
            # 1. Sentence aware
            for chunk_text in sentence_chunking(eng_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "sentence",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": "en"
                })
            for chunk_text in sentence_chunking(trans_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "sentence",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": lang
                })

            # 2. Sliding window
            for chunk_text in sliding_chunking(eng_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "sliding",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": "en"
                })
            for chunk_text in sliding_chunking(trans_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "sliding",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": lang
                })

            # 3. Semantic grouping
            for chunk_text in semantic_chunking(eng_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "semantic",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": "en"
                })
            for chunk_text in semantic_chunking(trans_text):
                c_counter += 1
                all_chunks.append({
                    "chunk_id": f"chk_{c_counter}",
                    "doc_id": doc_id,
                    "query_id": rec["query_id"],
                    "strategy": "semantic",
                    "text": chunk_text,
                    "english_text": eng_text,
                    "hindi_text": trans_text,
                    "language": lang
                })

    print(f"Generated {len(all_chunks)} chunks for FAISS index.", flush=True)
    print(f"Loading embedding model {MODEL_NAME}...", flush=True)
    embedder = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"SUCCESSFULLY CREATED FAISS INDEX ({index.ntotal} vectors) AND METADATA!", flush=True)

if __name__ == "__main__":
    create_seed_index()
