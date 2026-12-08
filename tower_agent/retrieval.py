"""Basic and advanced retrieval over the section chunks.

Basic    : FAISS semantic top-K (Gemini embeddings). This is the Hands-on 1 baseline.
Advanced : 1. identifier extraction (model + warning codes, regex, no LLM)
           2. metadata filter: drop sections written for a DIFFERENT model
           3. hybrid BM25 (code-aware tokenizer) + FAISS, fused with weighted RRF
           4. FlashRank cross-encoder rerank -> top-K
Both return RetrievalResult objects so they can be scored with the same metrics.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from . import config
from .knowledge import load_chunks

# ---------------------------------------------------------------- identifiers / query transformation
MODEL_RE = re.compile(r"\b(ns[-\s]?200|ns[-\s]?220|gl[-\s]?100)\b", re.I)
CODE_RE = re.compile(r"\b([ahp])[-\s]?(\d{2})\b", re.I)

# A code that exists on only one model lets us infer the model when the question omits it.
# A-17 is deliberately absent: NS-200 (temperature) and NS-220 (humidity) both use it.
CODE_TO_MODEL = {"A-71": "NS-200", "A-18": "NS-200", "H-08": "NS-220", "P-04": "GL-100"}


@dataclass
class Identifiers:
    models: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    inferred_model: str | None = None   # filled from CODE_TO_MODEL when no model was stated

    @property
    def model(self) -> str | None:
        """The single model to filter on, or None when absent or ambiguous."""
        if len(self.models) == 1:
            return self.models[0]
        if not self.models and self.inferred_model:
            return self.inferred_model
        return None


def extract_identifiers(text: str) -> Identifiers:
    models = []
    for m in MODEL_RE.findall(text):
        norm = re.sub(r"[-\s]", "", m).upper()
        norm = f"{norm[:2]}-{norm[2:]}"
        if norm not in models:
            models.append(norm)
    codes = []
    for letter, num in CODE_RE.findall(text):
        code = f"{letter.upper()}-{num}"
        if code in config.WARNING_CODES and code not in codes:
            codes.append(code)
    inferred = None
    if not models:
        implied = {CODE_TO_MODEL[c] for c in codes if c in CODE_TO_MODEL}
        if len(implied) == 1:
            inferred = implied.pop()
    return Identifiers(models, codes, inferred)


def passes_model_filter(doc: Document, model: str | None) -> bool:
    """Keep general sections and sections for the requested model; drop other models' sections."""
    primary = doc.metadata.get("primary_model")
    return model is None or primary is None or primary == model


# ---------------------------------------------------------------- tokenizer (BM25)
TOKEN_RE = re.compile(r"[a-z]{1,3}-\d{2,3}|[a-z0-9]+")


def code_aware_tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, keep identifiers whole: 'A-17?' -> 'a-17', 'NS-200,' -> 'ns-200'."""
    return TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------- shared indexes
@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    config.require_api_key()
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL,
                                        request_options={"timeout": config.LLM_TIMEOUT_SECONDS})


def _corpus_hash(chunks) -> str:
    h = hashlib.sha256(config.EMBEDDING_MODEL.encode())
    for c in chunks:
        h.update(c.metadata["chunk_id"].encode() + c.page_content.encode())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def get_vector_store() -> FAISS:
    """FAISS index over all chunks, cached on disk by a hash of the corpus (re-embeds only on change)."""
    chunks = list(load_chunks())
    path = config.INDEX_DIR / _corpus_hash(chunks)
    if path.exists():
        # Safe: this index was written by this project (pickle of our own metadata)
        return FAISS.load_local(str(path), get_embeddings(), allow_dangerous_deserialization=True)
    store = FAISS.from_documents(chunks, get_embeddings(), ids=[c.metadata["chunk_id"] for c in chunks])
    path.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    return store


@lru_cache(maxsize=1)
def get_reranker():
    from flashrank import Ranker
    config.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return Ranker(model_name=config.RERANKER_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))


# ---------------------------------------------------------------- results
@dataclass
class RetrievedChunk:
    doc: Document
    score: float | None = None          # reranker score (advanced) or FAISS distance (basic)
    stages: dict = field(default_factory=dict)  # rank in each stage, for traceability

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]

    @property
    def section_id(self) -> str:
        return self.doc.metadata["section_id"]


@dataclass
class RetrievalResult:
    query: str
    system: str
    chunks: list[RetrievedChunk]
    trace: dict = field(default_factory=dict)

    @property
    def section_ids(self) -> list[str]:
        """Ranked, de-duplicated section IDs (the unit used for scoring)."""
        out = []
        for c in self.chunks:
            if c.section_id not in out:
                out.append(c.section_id)
        return out


# ---------------------------------------------------------------- basic
def basic_search(query: str, k: int = config.TOP_K) -> RetrievalResult:
    hits = get_vector_store().similarity_search_with_score(query, k=k)
    chunks = [RetrievedChunk(d, float(s), {"faiss_rank": i}) for i, (d, s) in enumerate(hits, start=1)]
    return RetrievalResult(query, "basic", chunks, {"method": "FAISS similarity top-k"})


# ---------------------------------------------------------------- advanced
def _rrf(rankings: list[list[str]], weights: tuple[float, ...], c: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (c + rank)
    return sorted(scores, key=scores.get, reverse=True)


def advanced_search(query: str, k: int = config.TOP_K, model_hint: str | None = None,
                    candidates: int = config.CANDIDATES_PER_RETRIEVER) -> RetrievalResult:
    """model_hint: the equipment model known from context (panel photo or site register).
    It is used only when the question itself names no model; an explicit model in the question wins."""
    from flashrank import RerankRequest

    ids = extract_identifiers(query)
    if len(ids.models) == 1:
        model, model_source = ids.models[0], "question"
    elif len(ids.models) > 1:
        model, model_source = None, "ambiguous (several models in question)"
    elif ids.inferred_model:
        model, model_source = ids.inferred_model, "inferred from code"
    elif model_hint in config.MODELS:
        model, model_source = model_hint, "context hint"
    else:
        model, model_source = None, "none"
    all_chunks = list(load_chunks())
    allowed = [c for c in all_chunks if passes_model_filter(c, model)]
    allowed_ids = {c.metadata["chunk_id"] for c in allowed}
    by_id = {c.metadata["chunk_id"]: c for c in all_chunks}

    # Query transformation: append the normalised identifiers so 'a17' or 'ns 200' still match exactly
    search_query = query
    extra = [x for x in ([model] if model else []) + ids.codes if x.lower() not in query.lower()]
    if extra:
        search_query = f"{query} ({' '.join(extra)})"

    # Hybrid: BM25 (code-aware) + FAISS, both restricted to the allowed sections
    bm25 = BM25Retriever.from_documents(allowed, k=candidates, preprocess_func=code_aware_tokenize)
    bm25_ids = [d.metadata["chunk_id"] for d in bm25.invoke(search_query)]
    faiss_hits = get_vector_store().similarity_search(
        search_query, k=candidates, fetch_k=len(all_chunks),
        filter=lambda md: md["chunk_id"] in allowed_ids)
    faiss_ids = [d.metadata["chunk_id"] for d in faiss_hits]
    fused = _rrf([bm25_ids, faiss_ids], config.HYBRID_WEIGHTS)

    # Rerank the fused candidates with the cross-encoder
    passages = [{"id": cid, "text": by_id[cid].page_content} for cid in fused]
    reranked = get_reranker().rerank(RerankRequest(query=search_query, passages=passages))
    rerank_order = [r["id"] for r in reranked]
    rerank_score = {r["id"]: float(r["score"]) for r in reranked}

    # Identifier-aware ranking (TG-01: search with the exact model and code together).
    # The cross-encoder treats A-17 / A-71 / A-18 as near-identical, so sections whose HEADING names
    # an asked-for code go first; FlashRank order is kept inside each group (stable sort).
    asked = set(ids.codes)
    final = sorted(rerank_order, key=lambda cid: 0 if asked & set(by_id[cid].metadata["title_codes"]) else 1)

    chunks = []
    for cid in final[:k]:
        chunks.append(RetrievedChunk(by_id[cid], rerank_score[cid], {
            "bm25_rank": bm25_ids.index(cid) + 1 if cid in bm25_ids else None,
            "faiss_rank": faiss_ids.index(cid) + 1 if cid in faiss_ids else None,
            "fused_rank": fused.index(cid) + 1,
            "rerank_rank": rerank_order.index(cid) + 1,
            "exact_code_match": bool(asked & set(by_id[cid].metadata["title_codes"])),
        }))
    trace = {
        "method": "identifier filter -> BM25 + FAISS (RRF) -> FlashRank -> exact-code ordering",
        "identifiers": {"models": ids.models, "codes": ids.codes, "inferred_model": ids.inferred_model},
        "model_filter": model,
        "model_source": model_source,
        "rerank": [(cid, round(rerank_score[cid], 3)) for cid in rerank_order],
        "filtered_out": sorted(set(by_id) - allowed_ids),
        "search_query": search_query,
        "bm25": bm25_ids, "faiss": faiss_ids, "fused": fused,
    }
    return RetrievalResult(query, "advanced", chunks, trace)
