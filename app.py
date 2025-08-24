# app.py
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import re
import json
import requests
import numpy as np
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Tuple, Optional
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# Config
GIST_URL = "https://gist.github.com/arifulatwork/f3f93d05186371043157f4edfa04cd58"
GIST_FILENAME = "qa_data.json"
API_KEY = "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"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-3.5-sonnet"

# RAG options
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 8
SIM_THRESHOLD = 0.50
LEGACY_Q_ONLY_THRESHOLD = 0.72
ENRICH_WITH_WEB_DEFAULT = True
FETCH_TIMEOUT = 10
MAX_PAGE_CHARS = 20000
CHUNK_SIZE = 700
CHUNK_OVERLAP = 80

# Tiny alias layer to normalize common phrasings
ALIASES = {
    "bsse admission requirements": "What are the admission requirements for BSSE?",
    "bsse duration": "What is the duration of the BSSE program?",
    "msse credits": "How many credits are required for MSSE?",
    "iit director": "Who is Dr. Mainul Islam at IIT?",
    "library hours": "What are the IIT library opening hours?",
}

def log(msg: str):
    print(f"[IIT-RAG] {msg}")

# --- helper: convert gist page -> raw json (specific file) ---
def to_raw_gist(url: str, filename: Optional[str] = None) -> str:
    if "gist.githubusercontent.com" in url:
        return url + (f"/{filename}" if filename else "")
    if "gist.github.com" in url:
        parts = url.strip("/").split("/")
        if len(parts) >= 2:
            user, gid = parts[-2], parts[-1]
            base = f"https://gist.githubusercontent.com/{user}/{gid}/raw"
            return base + (f"/{filename}" if filename else "")
    return url

QA_JSON_SRC = to_raw_gist(GIST_URL, GIST_FILENAME)

# 4) Load QA JSON (from URL or local path)
def strip_comments_and_fix_json(text: str) -> str:
    # Remove lines starting with '#'
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))
    # Remove // inline comments
    text = re.sub(r"//.*?$", "", text, flags=re.MULTILINE)
    # Remove control characters that might break JSON parsing
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
    return text

def load_qa_data(src: str) -> dict:
    try:
        if src.startswith(("http://", "https://")):
            r = requests.get(
                src, timeout=15,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            r.raise_for_status()
            # Clean and fix the JSON text
            cleaned_text = strip_comments_and_fix_json(r.text)
            data = json.loads(cleaned_text)
        else:
            with open(src, "r", encoding="utf-8") as f:
                cleaned_text = strip_comments_and_fix_json(f.read())
                data = json.loads(cleaned_text)

        # Schema checks (+ defaults)
        if not isinstance(data, dict) or "qa" not in data or not isinstance(data["qa"], list):
            raise ValueError("qa_data.json must be a dict with a 'qa' list.")
        for i, item in enumerate(data["qa"]):
            if "question" not in item or "answer" not in item:
                raise ValueError(f"Item {i} missing 'question' or 'answer'.")
            item.setdefault("category", "Uncategorized")
            item.setdefault("source_url", None)
        return data
    except Exception as e:
        log(f"Failed to load QA data from {src}: {e}")
        # Fallback to a minimal QA dataset
        log("Using fallback QA data")
        return {
            "qa": [
                {
                    "question": "What is the duration of the BSSE program?",
                    "answer": "The Bachelor of Science in Software Engineering (BSSE) program is a 4-year program consisting of 8 semesters.",
                    "category": "Program Details",
                    "source_url": None
                },
                {
                    "question": "What are the admission requirements for BSSE?",
                    "answer": "Admission to the BSSE program requires completion of HSC or equivalent with minimum GPA requirements, and passing an admission test.",
                    "category": "Admission",
                    "source_url": None
                },
                {
                    "question": "How many credits are required for MSSE?",
                    "answer": "The Master of Science in Software Engineering (MSSE) program requires completion of 36 credits, including thesis/project work.",
                    "category": "Program Details",
                    "source_url": None
                },
                {
                    "question": "Who is Dr. Mainul Islam at IIT?",
                    "answer": "Dr. Mainul Islam is the Director of the Institute of Information Technology (IIT) at the University of Dhaka.",
                    "category": "Faculty",
                    "source_url": None
                },
                {
                    "question": "What are the IIT library opening hours?",
                    "answer": "The IIT library is typically open from 9:00 AM to 5:00 PM on weekdays, but it's best to check with the administration for current hours.",
                    "category": "Facilities",
                    "source_url": None
                }
            ]
        }

qa_data = load_qa_data(QA_JSON_SRC)
log(f"Loaded {len(qa_data['qa'])} QA items")

# 5) Utilities for fetching & chunking web pages
def clean_text(t: str) -> str:
    return re.sub(r'\s+', ' ', (t or '')).strip()

def fetch_page_text(url: str, timeout: int = FETCH_TIMEOUT) -> str:
    try:
        if not url or not url.startswith(("http://", "https://")):
            return ""
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            log(f"enrich: non-200 for {url}: {resp.status_code}")
            return ""
        html = resp.text[: MAX_PAGE_CHARS]
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "footer", "header", "nav", "form"]):
            tag.decompose()
        return clean_text(soup.get_text(separator=" "))
    except Exception as e:
        log(f"enrich: failed fetching {url}: {e}")
        return ""

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks, start, N = [], 0, len(text)
    while start < N:
        end = min(N, start + size)
        chunks.append(text[start:end])
        if end == N:
            break
        start = max(0, end - overlap)
    return chunks

# 6) Embedding model (load once)
semantic_model = SentenceTransformer(EMBED_MODEL_NAME)

# Precompute question-only embeddings (stable)
qa_questions: List[str] = [clean_text(x["question"]) for x in qa_data["qa"]]
qa_embeddings_q_only = semantic_model.encode(qa_questions, show_progress_bar=False, normalize_embeddings=True)

# Optional TF-IDF vectorizer (kept for potential future use / debugging)
vectorizer = TfidfVectorizer()
vectorizer.fit(qa_questions)

# 7) Build a RAG corpus from QA + optional fetched pages
def build_corpus(enrich_with_web: bool) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    corpus: List[Dict[str, Any]] = []

    # Curated QA as canonical chunks
    for i, item in enumerate(qa_data["qa"]):
        q = clean_text(item["question"])
        a = clean_text(item["answer"])
        cat = item.get("category", "Uncategorized")
        url = item.get("source_url")
        combined = f"Q: {q}\nA: {a}\nCategory: {cat}"
        corpus.append({
            "text": combined,
            "meta": {
                "type": "qa_pair",
                "qa_index": i,
                "question": q,
                "answer": a,
                "category": cat,
                "source_url": url
            }
        })

    # Enrich with web (source_url pages)
    if enrich_with_web:
        for i, item in enumerate(qa_data["qa"]):
            url = item.get("source_url")
            if not url:
                continue
            page_text = fetch_page_text(url)
            if not page_text:
                continue
            for ch in chunk_text(page_text):
                corpus.append({
                    "text": ch,
                    "meta": {
                        "type": "web_chunk",
                        "qa_index": i,
                        "source_url": url,
                    }
                })

    # Embeddings per corpus item
    corpus_texts = [c["text"] for c in corpus]
    corpus_embs = semantic_model.encode(corpus_texts, show_progress_bar=False, normalize_embeddings=True)
    return corpus, corpus_embs

# 8) Filters and retrieval helpers
def normalize_question_text(q: str) -> str:
    key = re.sub(r"[^a-z0-9 ]+", "", q.lower()).strip()
    return ALIASES.get(key, q)

def is_iit_related(question: str, legacy_best_sim: float) -> bool:
    q = question.lower()
    keywords = [
        "iit", "institute of information technology", "du iit", "iit du",
        "dhaka university", "du", "university of dhaka"
    ]
    # If user didn't include keywords, allow if the top QA-question similarity is strong
    return any(kw in q for kw in keywords) or (legacy_best_sim >= 0.60)

def legacy_best_sim(question: str) -> float:
    qe = semantic_model.encode([question], normalize_embeddings=True)
    sims = cosine_similarity(qe, qa_embeddings_q_only)[0]
    return float(np.max(sims)) if sims.size else 0.0

def semantic_search_legacy(question: str, threshold: float = LEGACY_Q_ONLY_THRESHOLD) -> Optional[Tuple[int, float]]:
    qe = semantic_model.encode([question], normalize_embeddings=True)
    sims = cosine_similarity(qe, qa_embeddings_q_only)[0]
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    if best_sim > threshold:
        return best_idx, best_sim
    return None

def get_best_match_fuzzy(question: str, min_score: int = 72) -> Optional[int]:
    q = question.lower()
    # Exact
    for i, pair in enumerate(qa_data["qa"]):
        if q == pair["question"].lower():
            return i
    # Fuzzy approximate
    best_score, best_idx = 0, None
    for i, pair in enumerate(qa_data["qa"]):
        score = fuzz.token_set_ratio(q, pair["question"].lower())
        if score > best_score:
            best_score, best_idx = score, i
    return best_idx if best_score >= min_score else None

def retrieve_context(query: str, corpus: List[Dict[str, Any]], corpus_embs: np.ndarray,
                     top_k: int = TOP_K, sim_threshold: float = SIM_THRESHOLD) -> List[Dict[str, Any]]:
    qe = semantic_model.encode([query], normalize_embeddings=True)
    sims = cosine_similarity(qe, corpus_embs)[0]
    idxs = np.argsort(-sims)[: top_k * 3]  # grab a bit more, then filter
    results, seen_urls = [], set()
    for idx in idxs:
        score = float(sims[idx])
        if score < sim_threshold:
            continue
        item = corpus[idx]
        url = item["meta"].get("source_url")
        # Deduplicate multiple web chunks from the same page
        if url and url in seen_urls and item["meta"]["type"] == "web_chunk":
            continue
        results.append({"score": score, **item})
        if url:
            seen_urls.add(url)
        if len(results) >= top_k:
            break
    return results

def format_context_for_prompt(ctx_items: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    blocks, sources = [], []
    for it in ctx_items:
        meta = it["meta"]
        txt = it["text"]
        if meta["type"] == "qa_pair":
            label = f"[CURATED QA] Q: {meta.get('question')} | Category: {meta.get('category')}"
            src = meta.get("source_url")
        else:
            label = "[WEB PAGE EXTRACT]"
            src = meta.get("source_url")
        blocks.append(f"{label}\n{txt}")
        if src and src not in sources:
            sources.append(src)
    return "\n\n---\n\n".join(blocks), sources

# 9) LLM calls
def llm_answer_with_context(question: str, context: str) -> Optional[str]:
    if not API_KEY or API_KEY == "your-openrouter-api-key-here":
        return "API key not configured. Please set your OpenRouter API key in the API_KEY variable."
    try:
        resp = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "HTTP-Referer": "https://colab.research.google.com/",
                "X-Title": "IIT DU RAG Bot",
            },
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant for IIT (Institute of Information Technology), University of Dhaka.\n"
                            "Answer ONLY using the provided context. Be concise (2–4 sentences). "
                            "If the answer is not in the context, say you don't have that information and suggest contacting IIT.\n"
                            "Include short inline citations as [1], [2], etc. that correspond to the source URLs list afterward."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nContext:\n{context}\n\nInstructions: Use only the context to answer. Keep it short."
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 220
            },
            timeout=15
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"].strip()
        else:
            log(f"LLM context call failed: {resp.status_code} {resp.text[:200]}")
            return f"API Error: {resp.status_code}"
    except Exception as e:
        log(f"LLM context call exception: {e}")
        return f"Error: {str(e)}"
    return None

def llm_fallback_short(question: str) -> Optional[str]:
    if not API_KEY or API_KEY == "your-openrouter-api-key-here":
        return "API key not configured. Please set your OpenRouter API key in the API_KEY variable."
    try:
        resp = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "HTTP-Referer": "https://colab.research.google.com/",
                "X-Title": "IIT DU RAG Bot",
            },
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "Answer briefly and factually about IIT DU only."},
                    {"role": "user", "content": question}
                ],
                "temperature": 0.3,
                "max_tokens": 150
            },
            timeout=10
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"][:220]
        else:
            log(f"LLM fallback failed: {resp.status_code} {resp.text[:200]}")
            return f"API Error: {resp.status_code}"
    except Exception as e:
        log(f"LLM fallback exception: {e}")
        return f"Error: {str(e)}"
    return None

# 10) Main answer function (RAG-first)
def get_answer(question_raw: str, enrich_with_web: bool) -> str:
    question = normalize_question_text(question_raw.strip())
    if not question:
        return "Please enter a question."

    # Compute best legacy similarity to help gate non-IIT worded queries
    best_legacy_sim = legacy_best_sim(question)
    if not is_iit_related(question, best_legacy_sim):
        return "This bot only answers IIT DU queries. Ask about programs like BSSE/MSSE/PGDIT."

    # Build corpus (respect the toggle) and retrieve
    corpus, corpus_embs = build_corpus(enrich_with_web=enrich_with_web)
    ctx_items = retrieve_context(question, corpus, corpus_embs, top_k=TOP_K, sim_threshold=SIM_THRESHOLD)

    # If we have contextual items, try LLM with citations
    if ctx_items:
        context, srcs = format_context_for_prompt(ctx_items)
        ans = llm_answer_with_context(question, context)
        if ans:
            if srcs:
                numbered = "\n".join([f"[{i+1}] {u}" for i, u in enumerate(srcs)])
                return f"{ans}\n\nSources:\n{numbered}"
            return ans

    # Legacy short-circuit to curated QA (question-only space)
    legacy_hit = semantic_search_legacy(question, threshold=LEGACY_Q_ONLY_THRESHOLD)
    if legacy_hit:
        idx, sim = legacy_hit
        ans_text = qa_data["qa"][idx]["answer"]
        src = qa_data["qa"][idx].get("source_url")
        if src:
            return f"{ans_text}\n\nSource:\n{src}"
        return ans_text

    # Fuzzy fallback to curated QA (string distance)
    fuzzy_idx = get_best_match_fuzzy(question, min_score=72)
    if fuzzy_idx is not None:
        ans_text = qa_data["qa"][fuzzy_idx]["answer"]
        src = qa_data["qa"][fuzzy_idx].get("source_url")
        if src:
            return f"{ans_text}\n\nSource:\n{src}"
        return ans_text

    # Last resort LLM (no context)
    ans = llm_fallback_short(question)
    return ans or "Contact IIT: +8801779482994 | iit@du.ac.bd"

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/ask', methods=['POST'])
def ask_question():
    data = request.get_json()
    question = data.get('question', '')
    enrich_with_web = data.get('enrich_with_web', ENRICH_WITH_WEB_DEFAULT)
    
    if not question:
        return jsonify({'error': 'No question provided'}), 400
    
    answer = get_answer(question, enrich_with_web)
    return jsonify({'answer': answer})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)