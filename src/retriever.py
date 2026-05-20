from src.config import (
    TOP_K,
    SIMILARITY_THRESHOLD
)

# ==================================================
# RETRIEVE DOCUMENTS
# ==================================================

def retrieve_documents(
    vectorstore,
    query
):

    retrieved_docs_with_scores = (
        vectorstore.similarity_search_with_score(
            query,
            k=TOP_K
        )
    )

    retrieved_docs = []

    # ==================================================
    # FILTER DOCUMENTS USING THRESHOLD
    # ==================================================

    for doc, score in retrieved_docs_with_scores:

        if score <= SIMILARITY_THRESHOLD:

            retrieved_docs.append(doc)

    # ==================================================
    # FALLBACK TOP RESULT
    # ==================================================

    if (
        not retrieved_docs
        and retrieved_docs_with_scores
    ):

        retrieved_docs.append(
            retrieved_docs_with_scores[0][0]
        )

    return retrieved_docs