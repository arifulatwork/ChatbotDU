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

# Optional: load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Optional web search dependency (preferred). If missing, we degrade gracefully.
try:
    from duckduckgo_search import DDGS
    HAS_DDG = True
except Exception:
    HAS_DDG = False

# -------------------------------------------------
# Flask setup
# -------------------------------------------------
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# -------------------------------------------------
# Config
# -------------------------------------------------
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-3.5-sonnet"
API_KEY = (os.getenv("OPENROUTER_API_KEY") or "").strip()

# Retrieval + embedding
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 8
SIM_THRESHOLD = 0.50
LEGACY_Q_ONLY_THRESHOLD = 0.72
ENRICH_WITH_WEB_DEFAULT = True

# Fetching + chunking
FETCH_TIMEOUT = 10
MAX_PAGE_CHARS = 20000
CHUNK_SIZE = 700
CHUNK_OVERLAP = 80

# Open mode: answer ANY question (not just IIT)
OPEN_MODE = True

# Web search settings
GENERAL_SEARCH_MAX_RESULTS = 6
PREFERRED_DOMAINS_IIT = ["iit.du.ac.bd", "du.ac.bd"]  # prefer for IIT/DU-like queries

# Tiny alias layer to normalize common phrasings
ALIASES = {
    "bsse admission requirements": "What are the admission requirements for BSSE?",
    "bsse duration": "What is the duration of the BSSE program?",
    "msse credits": "How many credits are required for MSSE?",
    "msse eligibility": "What is the eligibility for MSSE?",
    "eligibility for msse": "What is the eligibility for MSSE?",
    "iit director": "Who is Dr. Mainul Islam at IIT?",
    "library hours": "What are the IIT library opening hours?",
    # Extras
    "bsse seats": "How many students are admitted to the BSSE program annually?",
    "bsse credits": "What is the total credit requirement for BSSE?",
    "bsse internship": "Is an internship required in the BSSE program?",
    "mit eligibility": "What are the eligibility requirements for MIT?",
    "pgdit weekend classes": "What is the class schedule for PGDIT?",
    "iit location": "Where is IIT located?",
    "dhaka university location": "Where is Dhaka University located?",
    "admission circular": "Where can I find IIT admission circulars?",
}

def log(msg: str):
    print(f"[IIT-RAG] {msg}")

# Reuse an HTTP session
HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "Mozilla/5.0 (IIT-RAG-Bot)"})


# -------------------------------------------------
# Load QA data
# -------------------------------------------------
def load_qa_data(path: str = "qa_data.json") -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "qa" not in data or not isinstance(data["qa"], list):
            raise ValueError("qa_data.json must be a dict with a 'qa' list.")
        for i, item in enumerate(data["qa"]):
            if "question" not in item or "answer" not in item:
                raise ValueError(f"Item {i} missing 'question' or 'answer'.")
            item.setdefault("category", "Uncategorized")
            item.setdefault("source_url", None)
        return data
    except Exception as e:
        log(f"Failed to load qa_data.json: {e}")
        return {
            "qa": [
                {
                    "question": "What is the duration of the BSSE program?",
                    "answer": "The BSSE program is 4 years (8 semesters).",
                    "category": "Program Details",
                    "source_url": None
                },
                {
                    "question": "What are the admission requirements for BSSE?",
                    "answer": "HSC or equivalent with required GPA and a qualifying admission test.",
                    "category": "Admission",
                    "source_url": None
                }
            ]
        }

qa_data = load_qa_data()
log(f"Loaded {len(qa_data['qa'])} QA items")


# -------------------------------------------------
# Utilities: clean, fetch, chunk
# -------------------------------------------------
def clean_text(t: str) -> str:
    return re.sub(r'\s+', ' ', (t or '')).strip()

def fetch_page_text(url: str, timeout: int = FETCH_TIMEOUT) -> str:
    try:
        if not url or not url.startswith(("http://", "https://")):
            return ""
        resp = HTTP.get(url, timeout=timeout)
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


# -------------------------------------------------
# Embeddings
# -------------------------------------------------
semantic_model = SentenceTransformer(EMBED_MODEL_NAME)

qa_questions: List[str] = [clean_text(x["question"]) for x in qa_data["qa"]]
qa_embeddings_q_only = semantic_model.encode(qa_questions, show_progress_bar=False, normalize_embeddings=True)

# (Optional) TF-IDF for future hybrid
vectorizer = TfidfVectorizer()
vectorizer.fit(qa_questions)


# -------------------------------------------------
# Build corpus (QA + optional QA source pages)
# -------------------------------------------------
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

    # Optional enrichment with source_url pages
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
                    "meta": {"type": "web_chunk", "qa_index": i, "source_url": url}
                })

    corpus_texts = [c["text"] for c in corpus]
    corpus_embs = semantic_model.encode(corpus_texts, show_progress_bar=False, normalize_embeddings=True)
    return corpus, corpus_embs

# Cache the base corpus
_BASE_CACHE: Dict[bool, Tuple[List[Dict[str, Any]], np.ndarray]] = {}

def get_base_corpus(enrich_with_web: bool) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    if enrich_with_web in _BASE_CACHE:
        return _BASE_CACHE[enrich_with_web]
    corpus, embs = build_corpus(enrich_with_web=enrich_with_web)
    _BASE_CACHE[enrich_with_web] = (corpus, embs)
    return corpus, embs


# -------------------------------------------------
# Light query classification (only to prefer IIT domains when relevant)
# -------------------------------------------------
def is_iit_like(question: str) -> bool:
    q = question.lower()
    iit_terms = [
        "iit", "institute of information technology", "iit du", "du iit",
        "bsse", "msse", "mit", "pgdit", "mphil", "phd",
        "dhaka university", "university of dhaka", "du"
    ]
    return any(k in q for k in iit_terms)


# -------------------------------------------------
# Small talk detection/response (instant, no web/model)
# -------------------------------------------------
SMALLTALK_RULES = [
    (re.compile(r"^(hi|hello|hey)\b", re.I), lambda _q: "Hi! 👋 How can I help you today?"),
    (re.compile(r"\bhow are you\b", re.I), lambda _q: "I’m doing well—thanks for asking! How are you?"),
    (re.compile(r"\b(what'?s up|wassup|sup)\b", re.I), lambda _q: "All good here! What can I do for you?"),
    (re.compile(r"\b(thank(s| you))\b", re.I), lambda _q: "You’re welcome! 😊"),
    (re.compile(r"\bwho are you\b", re.I), lambda _q: "I’m your IIT DU assistant—happy to answer IIT questions or anything else you’re curious about."),
    (re.compile(r"\bbye|goodbye|see you\b", re.I), lambda _q: "Bye! Have a great day! 👋"),
]

def smalltalk_response(q: str) -> Optional[str]:
    for pat, fn in SMALLTALK_RULES:
        if pat.search(q):
            return fn(q)
    return None


# -------------------------------------------------
# Web search (domain-preferred or general)
# -------------------------------------------------
def search_web(query: str,
               max_results: int = GENERAL_SEARCH_MAX_RESULTS,
               domains: Optional[List[str]] = None) -> List[str]:
    """Return a few URLs for the query. If domains is provided, prefer site: filters."""
    urls: List[str] = []
    dq = query
    if domains:
        dq = f"{query} " + " ".join([f"site:{d}" for d in domains])

    if HAS_DDG:
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(dq, max_results=max_results):
                    u = (r.get("href") or r.get("url") or "").strip()
                    if u.startswith(("http://", "https://")):
                        urls.append(u)
        except Exception as e:
            log(f"ddg search error: {e}")

    # Heuristic fallback if library missing or no results
    if not urls:
        seeds = []
        if domains:
            for d in domains:
                seeds += [
                    f"https://{d}/contact", f"https://{d}/about",
                    f"https://{d}", f"https://{d}/campus-life",
                    f"https://{d}/admission", f"https://{d}/programs",
                ]
        else:
            # Very generic safe seeds for “world” questions
            seeds = [
                "https://en.wikipedia.org/wiki/Main_Page",
                "https://www.britannica.com/",
            ]
        urls = list(dict.fromkeys(seeds))[:max_results]
    return urls

def build_corpus_with_search(enrich_with_web: bool, query: str, domains: Optional[List[str]]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Base corpus (QA + any QA source_url pages), plus search pages.
    If 'domains' is None, it will search the general web.
    """
    base_corpus, base_embs = get_base_corpus(enrich_with_web=enrich_with_web)
    corpus = list(base_corpus)  # shallow copy
    extra_urls = search_web(query, max_results=GENERAL_SEARCH_MAX_RESULTS, domains=domains)

    # Avoid duplicates against base corpus URLs
    seen_urls = set([it["meta"].get("source_url") for it in base_corpus if it["meta"].get("source_url")])
    new_chunks: List[str] = []

    for url in extra_urls:
        if url in seen_urls:
            continue
        page_text = fetch_page_text(url)
        if not page_text:
            continue
        for ch in chunk_text(page_text):
            corpus.append({
                "text": ch,
                "meta": {"type": "web_chunk", "qa_index": None, "source_url": url}
            })
            new_chunks.append(ch)
        seen_urls.add(url)

    if not new_chunks:
        return corpus, base_embs

    new_embs = semantic_model.encode(new_chunks, show_progress_bar=False, normalize_embeddings=True)
    corpus_embs = np.vstack([base_embs, new_embs])
    return corpus, corpus_embs


# -------------------------------------------------
# Retrieval helpers
# -------------------------------------------------
def normalize_question_text(q: str) -> str:
    key = re.sub(r"[^a-z0-9 ]+", "", q.lower()).strip()
    return ALIASES.get(key, q)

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
    idxs = np.argsort(-sims)[: top_k * 3]
    results, seen_urls = [], set()
    for idx in idxs:
        score = float(sims[idx])
        if score < sim_threshold:
            continue
        item = corpus[idx]
        url = item["meta"].get("source_url")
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


# -------------------------------------------------
# LLM calls
# -------------------------------------------------
def llm_answer_with_context(question: str, context: str) -> Optional[str]:
    if not API_KEY:
        return None
    try:
        resp = HTTP.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "HTTP-Referer": "https://local.app/",
                "X-Title": "IIT DU RAG Bot",
            },
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant. Use ONLY the provided context. "
                            "Be concise (2–4 sentences). If the answer is not in the context, say so. "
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
            return None
    except Exception as e:
        log(f"LLM context call exception: {e}")
        return None

def llm_fallback_short(question: str) -> Optional[str]:
    if not API_KEY:
        return None
    try:
        resp = HTTP.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "HTTP-Referer": "https://local.app/",
                "X-Title": "IIT DU RAG Bot",
            },
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "Answer briefly and helpfully."},
                    {"role": "user", "content": question}
                ],
                "temperature": 0.3,
                "max_tokens": 300
            },
            timeout=10
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"][:220]
        else:
            log(f"LLM fallback failed: {resp.status_code} {resp.text[:200]}")
            return None
    except Exception as e:
        log(f"LLM fallback exception: {e}")
        return None


# -------------------------------------------------
# Main answer function (Open-mode RAG-first)
# -------------------------------------------------
def get_answer(question_raw: str, enrich_with_web: bool) -> str:
    question = normalize_question_text(question_raw.strip())
    if not question:
        return "Please enter a question."

    # 0) Small talk: answer instantly without model/web
    st = smalltalk_response(question)
    if st:
        return st

    # 1) Exact/semantic from QA (preferred)
    legacy_hit = semantic_search_legacy(question, threshold=LEGACY_Q_ONLY_THRESHOLD)
    if legacy_hit:
        idx, _sim = legacy_hit
        ans_text = qa_data["qa"][idx]["answer"]
        src = qa_data["qa"][idx].get("source_url")
        return f"{ans_text}\n\nSource:\n{src}" if src else ans_text

    # 2) Fuzzy from QA
    fuzzy_idx = get_best_match_fuzzy(question, min_score=72)
    if fuzzy_idx is not None:
        ans_text = qa_data["qa"][fuzzy_idx]["answer"]
        src = qa_data["qa"][fuzzy_idx].get("source_url")
        return f"{ans_text}\n\nSource:\n{src}" if src else ans_text

    # 3) Web enrichment + LLM (outside search)
    if enrich_with_web:
        domains = PREFERRED_DOMAINS_IIT if is_iit_like(question) else None
        corpus, corpus_embs = build_corpus_with_search(enrich_with_web=True, query=question, domains=domains)
        ctx_items = retrieve_context(question, corpus, corpus_embs, top_k=TOP_K, sim_threshold=SIM_THRESHOLD)
        if ctx_items:
            context, srcs = format_context_for_prompt(ctx_items)
            ans = llm_answer_with_context(question, context)
            if ans:
                if srcs:
                    numbered = "\n".join([f"[{i+1}] {u}" for i, u in enumerate(srcs)])
                    return f"{ans}\n\nSources:\n{numbered}"
                return ans

    # 4) Model-only fallback (ChatGPT-style “based on understanding”)
    ans = llm_fallback_short(question)
    if ans:
        return ans

    # 5) Absolute fallback if no model key / offline
    return "Sorry, I couldn't find enough information right now."


# -------------------------------------------------
# Flask routes
# -------------------------------------------------
@app.route('/')
def index():
    # Serve your chat UI from templates/index.html
    return render_template('index.html')

@app.route('/api/ask', methods=['POST'])
def ask_question():
    data = request.get_json(force=True, silent=True) or {}
    question = data.get('question', '')
    enrich_with_web = data.get('enrich_with_web', ENRICH_WITH_WEB_DEFAULT)
    if not question:
        return jsonify({'error': 'No question provided'}), 400
    answer = get_answer(question, enrich_with_web)
    return jsonify({'answer': answer})

# Optional: health check
@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"}), 200


# -------------------------------------------------
# Entrypoint
# -------------------------------------------------
if __name__ == '__main__':
    # Host on all interfaces for testing; change as needed in production
    app.run(debug=True, host='0.0.0.0', port=5000)
