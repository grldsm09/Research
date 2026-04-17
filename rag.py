from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Set
import re

from rank_bm25 import BM25Okapi
from config import KNOWLEDGE_DIR


# -----------------------------
# text helpers
# -----------------------------
def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: str) -> List[str]:
    """
    Tokenizer for BM25.
    Keeps useful technical tokens like:
    - series-parallel
    - open_circuit
    - led
    - r1
    - 10ohm
    """
    text = text.lower()
    text = text.replace("series-parallel", "series_parallel")
    text = text.replace("open circuit", "open_circuit")
    text = text.replace("short circuit", "short_circuit")
    text = text.replace("wrong polarity", "wrong_polarity")
    text = text.replace("disconnected branch", "disconnected_branch")
    text = text.replace("floating node", "floating_node")
    text = text.replace("voltage source", "voltage_source")

    text = re.sub(r"[^a-z0-9\s_\-#/\.]", " ", text)
    toks = [t for t in text.split() if len(t) > 1]

    return toks


def _split_paragraphs(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    return parts if parts else [text]


def _chunk_text(text: str, max_chars: int = 850, min_chars: int = 180) -> List[str]:
    """
    Paragraph-first chunking.
    Better than raw character slicing for knowledge text files.
    """
    parts = _split_paragraphs(text)
    if not parts:
        return []

    merged: List[str] = []
    cur = ""

    for part in parts:
        part = _normalize_space(part)

        if not cur:
            cur = part
            continue

        if len(cur) + 2 + len(part) <= max_chars:
            cur += "\n\n" + part
        else:
            merged.append(cur)
            cur = part

    if cur:
        merged.append(cur)

    # Split oversized chunks by sentences
    final_chunks: List[str] = []
    for chunk in merged:
        if len(chunk) <= max_chars:
            final_chunks.append(chunk)
            continue

        sents = re.split(r"(?<=[.!?])\s+", chunk)
        buf = ""

        for sent in sents:
            sent = sent.strip()
            if not sent:
                continue

            if not buf:
                buf = sent
            elif len(buf) + 1 + len(sent) <= max_chars:
                buf += " " + sent
            else:
                final_chunks.append(buf)
                buf = sent

        if buf:
            final_chunks.append(buf)

    # Merge tiny chunks if possible
    compact: List[str] = []
    for chunk in final_chunks:
        if compact and len(chunk) < min_chars and len(compact[-1]) + 2 + len(chunk) <= max_chars:
            compact[-1] += "\n\n" + chunk
        else:
            compact.append(chunk)

    return compact


# -----------------------------
# category helpers
# -----------------------------
def _file_category(name: str) -> str:
    n = name.lower()

    if "open" in n or "floating" in n:
        return "open_circuit"
    if "short" in n or "bypass" in n:
        return "short_circuit"
    if "polarity" in n:
        return "wrong_polarity"
    if "led" in n:
        return "led"
    if "diode" in n:
        return "diode"
    if "resistor" in n:
        return "resistor"
    if "capacitor" in n:
        return "capacitor"
    if "inductor" in n or "coil" in n:
        return "inductor"
    if "switch" in n:
        return "switch"
    if "parallel" in n and "series" in n:
        return "series_parallel"
    if "series_parallel" in n or "series-parallel" in n:
        return "series_parallel"
    if "parallel" in n:
        return "parallel"
    if "series" in n:
        return "series"
    if "branch" in n:
        return "branch"
    if "junction" in n or "crossing" in n or "node" in n:
        return "node"
    if "ocr" in n or "alias" in n or "label" in n:
        return "ocr_alias"
    if "bbox" in n or "annotation" in n or "red_box" in n:
        return "bbox"
    if "unknown" in n or "unclear" in n or "conservative" in n:
        return "unknown"
    if "feedback" in n or "output" in n or "json" in n:
        return "feedback_format"

    return "general"


def _guess_query_categories(query: str) -> Set[str]:
    q = query.lower()
    cats: Set[str] = set()

    checks = {
        "open_circuit": ["open_circuit", "open circuit", "disconnected", "floating", "gap"],
        "short_circuit": ["short_circuit", "short circuit", "bypass"],
        "wrong_polarity": ["wrong_polarity", "wrong polarity", "reversed"],
        "series_parallel": ["series_parallel", "series-parallel"],
        "parallel": ["parallel"],
        "series": ["series"],
        "branch": ["branch"],
        "led": ["led"],
        "diode": ["diode"],
        "resistor": ["resistor"],
        "capacitor": ["capacitor"],
        "inductor": ["inductor", "coil"],
        "switch": ["switch"],
        "node": ["junction", "crossing", "node"],
        "ocr_alias": ["ocr", "label", "alias"],
        "bbox": ["bbox", "annotation", "red box", "red_box"],
        "unknown": ["unknown", "unclear", "blur", "blurry"],
        "feedback_format": ["json", "feedback", "output"],
    }

    for cat, keywords in checks.items():
        if any(k in q for k in keywords):
            cats.add(cat)

    if not cats:
        cats.add("general")

    return cats


def _expand_query_tokens(tokens: List[str]) -> List[str]:
    """
    Small controlled expansion.
    Avoids huge noisy expansion while helping BM25.
    """
    expanded = list(tokens)
    token_set = set(tokens)

    synonym_map = {
        "battery": ["source", "voltage_source", "supply", "bat"],
        "source": ["battery", "voltage_source", "supply"],
        "resistor": ["r"],
        "led": ["light_emitting_diode"],
        "diode": ["d"],
        "capacitor": ["c", "cap"],
        "inductor": ["l", "coil", "choke"],
        "switch": ["sw"],
        "ground": ["gnd"],
        "open_circuit": ["disconnected", "floating_node", "gap"],
        "short_circuit": ["bypass"],
        "wrong_polarity": ["reversed"],
        "series_parallel": ["series", "parallel"],
    }

    for tok in list(token_set):
        if tok in synonym_map:
            expanded.extend(synonym_map[tok])

    return expanded


# -----------------------------
# document loading
# -----------------------------
def _load_docs() -> List[Dict]:
    docs: List[Dict] = []

    if not KNOWLEDGE_DIR.exists():
        return docs

    for p in sorted(KNOWLEDGE_DIR.rglob("*.txt")):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception:
            continue

        if not txt:
            continue

        filename = p.name
        category = _file_category(filename)
        chunks = _chunk_text(txt)

        for idx, chunk in enumerate(chunks, start=1):
            docs.append(
                {
                    "source": f"{filename}#chunk{idx}",
                    "filename": filename,
                    "category": category,
                    "text": chunk,
                }
            )

    return docs


_DOCS: List[Dict] | None = None
_TOKS: List[List[str]] | None = None
_BM25: BM25Okapi | None = None


def _init():
    global _DOCS, _TOKS, _BM25
    if _DOCS is not None:
        return

    _DOCS = _load_docs()
    _TOKS = []

    for d in _DOCS:
        combined = f"{d['filename']} {d['category']} {d['text']}"
        _TOKS.append(_tokenize(combined))

    _BM25 = BM25Okapi(_TOKS) if _DOCS else None


def refresh_knowledge():
    """
    Call this if you add/remove txt files while the app is running.
    """
    global _DOCS, _TOKS, _BM25
    _DOCS = None
    _TOKS = None
    _BM25 = None
    _init()


# -----------------------------
# scoring helpers
# -----------------------------
def _dedupe_key(text: str) -> str:
    return _normalize_space(text.lower())[:240]


def _score_docs(query: str) -> List[tuple[int, float]]:
    _init()
    if not _DOCS or not _BM25:
        return []

    qtok = _expand_query_tokens(_tokenize(query))
    if not qtok:
        return []

    qcats = _guess_query_categories(query)
    raw_scores = _BM25.get_scores(qtok)

    ranked: List[tuple[int, float]] = []

    qset = set(qtok)

    for i, base_score in enumerate(raw_scores):
        doc = _DOCS[i]
        score = float(base_score)

        # Boost matching category
        if doc["category"] in qcats:
            score += 1.40

        # Filename overlap boost
        fname_tokens = set(_tokenize(doc["filename"]))
        overlap = len(qset & fname_tokens)
        score += overlap * 0.30

        # Mild text keyword boosts
        text_l = doc["text"].lower()
        if "open_circuit" in qset and ("open circuit" in text_l or "disconnected" in text_l):
            score += 0.60
        if "short_circuit" in qset and ("short circuit" in text_l or "bypass" in text_l):
            score += 0.60
        if "wrong_polarity" in qset and ("wrong polarity" in text_l or "reversed" in text_l):
            score += 0.60

        ranked.append((i, score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


# -----------------------------
# public retrieval
# -----------------------------
def retrieve_context(
    query: str,
    top_k: int = 5,
    min_score: float = 0.85,
    per_category_limit: int = 2,
) -> str:
    """
    Returns a context block for prompt injection.

    Recommended defaults for larger knowledge bases:
    - top_k=5
    - min_score around 0.85
    - per_category_limit=2

    This keeps retrieval focused even with 256 files.
    """
    ranked = _score_docs(query)
    if not ranked or not _DOCS:
        return ""

    blocks: List[str] = []
    seen_text = set()
    category_count: Dict[str, int] = {}

    for i, score in ranked:
        if len(blocks) >= top_k:
            break
        if score < min_score:
            continue

        doc = _DOCS[i]
        cat = doc["category"]
        text = doc["text"]

        key = _dedupe_key(text)
        if key in seen_text:
            continue

        if category_count.get(cat, 0) >= per_category_limit:
            continue

        seen_text.add(key)
        category_count[cat] = category_count.get(cat, 0) + 1

        blocks.append(
            f"[Source: {doc['source']} | Category: {cat} | Score: {score:.2f}]\n{text}"
        )

    return "\n\n".join(blocks)


def retrieve_context_debug(
    query: str,
    top_k: int = 8,
    min_score: float = 0.0,
) -> List[Dict]:
    """
    Debug helper.
    Returns structured retrieval results so you can inspect what the retriever is doing.
    """
    ranked = _score_docs(query)
    if not ranked or not _DOCS:
        return []

    out: List[Dict] = []
    for i, score in ranked[:top_k]:
        if score < min_score:
            continue

        doc = _DOCS[i]
        out.append(
            {
                "source": doc["source"],
                "filename": doc["filename"],
                "category": doc["category"],
                "score": round(float(score), 3),
                "text": doc["text"],
            }
        )

    return out