# ==================================================
# REFINE DOCUMENTS
# ==================================================

def refine_documents(docs):

    unique_docs = []

    seen = set()

    for doc in docs:

        text = doc.page_content.strip()

        if text not in seen:

            unique_docs.append(doc)

            seen.add(text)

    return unique_docs