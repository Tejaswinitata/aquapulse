"""Tiny retrieval step over knowledge/*.md using TF-IDF (scikit-learn). No vector database needed.
Swap in ChromaDB/FAISS later without changing the callers: retrieve(query, k) -> [{source, text, score}]."""
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
_INDEX = {"stamp": None}


def _load(directory):
    chunks = []
    for f in sorted(Path(directory).glob("*.md")):
        if f.name.lower() == "readme.md":
            continue
        blocks = [b.strip() for b in f.read_text(encoding="utf-8-sig").split("\n\n") if b.strip()]
        title = blocks[0].lstrip("# ").strip() if blocks and blocks[0].startswith("#") else f.stem
        for b in blocks:
            if b.startswith("#"):
                continue
            chunks.append({"source": f.stem, "title": title, "text": b})
    return chunks


def _index(directory):
    files = sorted(Path(directory).glob("*.md"))
    stamp = tuple((f.name, f.stat().st_mtime) for f in files)
    if _INDEX["stamp"] != (str(directory), stamp):
        chunks = _load(directory)
        if chunks:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            mat = vec.fit_transform([c["title"] + " " + c["text"] for c in chunks])
        else:
            vec = mat = None
        _INDEX.update(stamp=(str(directory), stamp), chunks=chunks, vec=vec, mat=mat)
    return _INDEX


def retrieve(query, k=3, min_score=0.05, directory=KNOWLEDGE_DIR):
    ix = _index(directory)
    if not ix["chunks"] or not query.strip():
        return []
    sims = cosine_similarity(ix["vec"].transform([query]), ix["mat"])[0]
    order = sims.argsort()[::-1][:k]
    return [{"source": ix["chunks"][i]["source"], "text": ix["chunks"][i]["text"], "score": float(sims[i])}
            for i in order if sims[i] >= min_score]
