import os
import streamlit as st

# ==================================================
# IMPORT MODULES
# ==================================================

from src.loader import (
    load_documents
)

from src.splitter import (
    split_documents
)

from src.embeddings import (
    load_embeddings
)

from src.vectorstore import (
    load_vectorstore,
    create_vectorstore
)

from src.query_rewriter import (
    rewrite_query
)

from src.retriever import (
    retrieve_documents
)

from src.reranker import (
    rerank_documents
)

from src.refiner import (
    refine_documents
)

from src.prompt_builder import (
    build_prompt
)

from src.llm import (
    load_llm
)

from src.config import (
    VECTOR_DB_PATH
)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Healthcare RAG Assistant",
    layout="wide"
)

# ==================================================
# TITLE
# ==================================================

st.title(
    "🏥 Healthcare RAG Assistant"
)

st.markdown(
    """
Ask healthcare-related questions based on uploaded healthcare documents using an advanced 6-stage RAG pipeline.
"""
)

# ==================================================
# EXAMPLE QUESTIONS
# ==================================================

with st.expander("💡 Example Questions"):

    st.markdown(
        """
- What are symptoms of dengue?
- How is diabetes diagnosed?
- Compare malaria and dengue symptoms.
- What treatment is recommended for hypertension?
"""
    )

# ==================================================
# LOAD EMBEDDINGS
# ==================================================

embeddings = load_embeddings()

# ==================================================
# LOAD VECTORSTORE
# ==================================================

@st.cache_resource
def initialize_vectorstore():

    # ==================================================
    # LOAD EXISTING VECTORSTORE
    # ==================================================

    if os.path.exists(VECTOR_DB_PATH):

        return load_vectorstore(
            embeddings
        )

    # ==================================================
    # CREATE NEW VECTORSTORE
    # ==================================================

    documents = load_documents(
        "uploads"
    )

    split_docs = split_documents(
        documents
    )

    vectorstore = create_vectorstore(
        split_docs,
        embeddings
    )

    return vectorstore

with st.spinner(
    "Loading Healthcare Knowledge Base..."
):

    vectorstore = initialize_vectorstore()

# ==================================================
# LOAD LLM
# ==================================================

llm = load_llm()

# ==================================================
# CHAT INPUT
# ==================================================

question = st.chat_input(
    "Ask a healthcare question..."
)

# ==================================================
# MAIN PIPELINE
# ==================================================

if question:

    # ==================================================
    # USER MESSAGE
    # ==================================================

    with st.chat_message("user"):

        st.write(question)

    with st.spinner(
        "Generating answer..."
    ):

        # ==================================================
        # STAGE 1 — QUERY REWRITE
        # ==================================================

        rewritten_query = rewrite_query(
            llm,
            question
        )

        # ==================================================
        # STAGE 2 — RETRIEVE
        # ==================================================

        retrieved_docs = retrieve_documents(
            vectorstore,
            rewritten_query
        )

        # ==================================================
        # HANDLE EMPTY RETRIEVAL
        # ==================================================

        if not retrieved_docs:

            response_text = (
                "The information is not available "
                "in the uploaded healthcare documents."
            )

            sources = []

        else:

            # ==================================================
            # STAGE 3 — RERANK
            # ==================================================

            reranked_docs = rerank_documents(
                rewritten_query,
                retrieved_docs
            )

            # ==================================================
            # STAGE 4 — REFINE
            # ==================================================

            refined_docs = refine_documents(
                reranked_docs
            )

            # ==================================================
            # STAGE 5 — INSERT CONTEXT
            # ==================================================

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc in refined_docs
                ]
            )

            sources = list(
                set(
                    [
                        f"{doc.metadata.get('source')} "
                        f"(Page {doc.metadata.get('page')})"
                        for doc in refined_docs
                    ]
                )
            )

            prompt = build_prompt(
                context,
                question
            )

            # ==================================================
            # STAGE 6 — GENERATE
            # ==================================================

            response = llm.invoke(
                prompt
            )

            response_text = response.content

            # ==================================================
            # REMOVE SOURCES IF NO VALID ANSWER
            # ==================================================

            if "not available" in response_text.lower():

                sources = []

    # ==================================================
    # ASSISTANT RESPONSE
    # ==================================================

    with st.chat_message("assistant"):

        st.write(response_text)

        # ==================================================
        # SHOW REWRITTEN QUERY
        # ==================================================

        if rewritten_query.lower() != question.lower():

            with st.expander(
                "🔄 View Rewritten Query"
            ):

                st.write(
                    rewritten_query
                )

        # ==================================================
        # SHOW SOURCES
        # ==================================================

        if sources:

            with st.expander(
                "📚 View Sources"
            ):

                for source in sources:

                    st.write(
                        f"• {source}"
                    )