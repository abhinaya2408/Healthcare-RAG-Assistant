from sentence_transformers import (
    CrossEncoder
)

# ==================================================
# LOAD RERANKER MODEL
# ==================================================

reranker = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2'
)

# ==================================================
# RERANK DOCUMENTS
# ==================================================

def rerank_documents(query, docs):

    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]

    scores = reranker.predict(
        pairs
    )

    ranked_docs = sorted(
        zip(scores, docs),
        reverse=True
    )

    return [
        doc
        for score, doc in ranked_docs
    ]