import os
import json
import faiss
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# -------------------------------
# 📘 Load Bible Data (single JSON)
# -------------------------------
BIBLE_PATH = "bible.json"

def load_bible(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Bible file '{path}' not found. Please upload bible.json.")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bible = {}
    if isinstance(data, dict):
        for book_name, book_data in data.items():
            bible[book_name] = book_data
    else:
        raise ValueError("Unexpected JSON structure in bible.json")

    if len(bible) == 0:
        raise ValueError("No Bible books loaded! Check your JSON file.")

    return bible

bible = load_bible(BIBLE_PATH)

# -------------------------------
# 🔎 Keyword Search
# -------------------------------
def keyword_search(query, bible, max_results=10):
    results = []
    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for c_idx, chapter in enumerate(chapters, start=1):
            chapter_num = chapter.get("chapter", c_idx) if isinstance(chapter, dict) else c_idx
            verse_list = chapter.get("verses", []) if isinstance(chapter, dict) else chapter
            for v_idx, verse_obj in enumerate(verse_list, start=1):
                if isinstance(verse_obj, dict):
                    text = verse_obj.get("text", "").strip()
                    verse_num = verse_obj.get("verse", v_idx)
                else:
                    text = str(verse_obj).strip()
                    verse_num = v_idx
                if query.lower() in text.lower():
                    results.append({"ref": f"{book_name} {chapter_num}:{verse_num}", "text": text})
                    if len(results) >= max_results:
                        return results
    return results

# -------------------------------
# 🧠 Semantic Search
# -------------------------------
def build_semantic_index(bible):
    verses = []
    refs = []

    for book_name, book_data in bible.items():
        chapters = book_data.get("chapters", [])
        for c_idx, chapter in enumerate(chapters, start=1):
            chapter_num = chapter.get("chapter", c_idx) if isinstance(chapter, dict) else c_idx
            verse_list = chapter.get("verses", []) if isinstance(chapter, dict) else chapter
            for v_idx, verse_obj in enumerate(verse_list, start=1):
                if isinstance(verse_obj, dict):
                    text = verse_obj.get("text", "").strip()
                    verse_num = verse_obj.get("verse", v_idx)
                else:
                    text = str(verse_obj).strip()
                    verse_num = v_idx
                if text:
                    verses.append(text)
                    refs.append(f"{book_name} {chapter_num}:{verse_num}")

    if len(verses) == 0:
        raise ValueError("No verses found. Check your bible.json structure.")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(verses, convert_to_numpy=True, show_progress_bar=False)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return model, index, verses, refs

model, index, verses, refs = build_semantic_index(bible)

def semantic_search(query, top_k=5):
    q_vec = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    D, I = index.search(q_vec, top_k)
    return [{"ref": refs[i], "text": verses[i], "score": float(D[0][j])} for j, i in enumerate(I[0])]

# -------------------------------
# 🌐 FastAPI App
# -------------------------------
app = FastAPI(title="Bible Search API", version="1.0")

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

@app.get("/")
def root():
    return {"message": "📖 Welcome to the Bible Search API. Use /keyword_search or /semantic_search."}

@app.post("/keyword_search")
def keyword_search_api(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    results = keyword_search(req.query, bible, max_results=req.top_k)
    return {"query": req.query, "results": results}

@app.post("/semantic_search")
def semantic_search_api(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    results = semantic_search(req.query, top_k=req.top_k)
    return {"query": req.query, "results": results}
