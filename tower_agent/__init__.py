"""Tower Site Assistant: a read-only LangChain agent for fictional JazzWorld tower-site training data.

Modules
-------
config      paths, model names and tunable settings
knowledge   load + chunk the three reference files (one chunk per section)
retrieval   basic (FAISS) and advanced (filter -> BM25+FAISS -> RRF -> FlashRank) retrievers
"""
