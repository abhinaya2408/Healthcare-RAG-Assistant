import os
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.embeddings import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

from sentence_transformers import (
    CrossEncoder
)

# ==================================================
# LOAD ENV VARIABLES
# ==================================================

load_dotenv()

groq_api_key = os.getenv(
    "GROQ_API_KEY"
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
# EMBEDDING MODEL
# ==================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==================================================
# RERANKER MODEL
# ==================================================

reranker = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2'
)

# ==================================================
# VECTOR DATABASE
# ==================================================

VECTOR_DB_PATH = "vectorstore"

@st.cache_resource
def load_vectorstore():

    # ==================================================
    # LOAD EXISTING VECTORSTORE
    # ==================================================

    if os.path.exists(VECTOR_DB_PATH):

        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )

        return vectorstore

    # ==================================================
    # LOAD PDF DOCUMENTS
    # ==================================================

    documents = []

    upload_folder = "uploads"

    pdf_files = [
        file
        for file in os.listdir(upload_folder)
        if file.endswith(".pdf")
    ]

    for file in pdf_files:

        file_path = os.path.join(
            upload_folder,
            file
        )

        loader = PyPDFLoader(
            file_path
        )

        docs = loader.load()

        for doc in docs:

            doc.metadata["source"] = file

        documents.extend(docs)

    # ==================================================
    # CHUNKING
    # ==================================================

    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    )

    split_docs = text_splitter.split_documents(
        documents
    )

    # ==================================================
    # VECTORSTORE CREATION
    # ==================================================

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    vectorstore.save_local(
        VECTOR_DB_PATH
    )

    return vectorstore

# ==================================================
# LOAD VECTORSTORE
# ==================================================

with st.spinner(
    "Loading Healthcare Knowledge Base..."
):

    vectorstore = load_vectorstore()

# ==================================================
# LOAD LLM
# ==================================================

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# ==================================================
# STAGE 1 — QUERY REWRITING
# ==================================================

def rewrite_query(query):

    query = query.strip()

    # ==================================================
    # SKIP REWRITING FOR SHORT QUERIES
    # ==================================================

    if len(query.split()) <= 3:

        return query

    rewrite_prompt = f"""
You are a healthcare query rewriter.

Rewrite ONLY healthcare-related queries
for better semantic retrieval.

If the query is:
- unrelated to healthcare
- unclear
- technical AI terminology
- abbreviations/acronyms

then return the original query unchanged.

Rules:
- Return ONLY the rewritten query
- Do NOT explain
- Do NOT expand abbreviations
- Keep it concise

User Query:
{query}
"""

    rewritten_response = llm.invoke(
        rewrite_prompt
    )

    return rewritten_response.content.strip()

# ==================================================
# STAGE 3 — RERANKING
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

# ==================================================
# STAGE 4 — REFINEMENT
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
        # STAGE 1 — REWRITE
        # ==================================================

        rewritten_query = rewrite_query(
            question
        )

        # ==================================================
        # STAGE 2 — RETRIEVE
        # ==================================================

        retrieved_docs_with_scores = (
            vectorstore.similarity_search_with_score(
                rewritten_query,
                k=5
            )
        )

        # ==================================================
        # SIMILARITY FILTERING
        # ==================================================

        SIMILARITY_THRESHOLD = 5.0

        retrieved_docs = []

        for doc, score in retrieved_docs_with_scores:

            if score <= SIMILARITY_THRESHOLD:

                retrieved_docs.append(doc)

        # ==================================================
        # FALLBACK TOP RESULT
        # ==================================================

        if not retrieved_docs and retrieved_docs_with_scores:

            retrieved_docs.append(
                retrieved_docs_with_scores[0][0]
            )

        # ==================================================
        # HANDLE NO DOCUMENTS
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

            prompt = f"""
You are a healthcare AI assistant.

Answer ONLY from the given context.

If information is unavailable,
say exactly:

The information is not available in the uploaded healthcare documents.

Context:
{context}

Question:
{question}
"""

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
        # SHOW REWRITTEN QUERY ONLY IF CHANGED
        # ==================================================

        if rewritten_query.lower() != question.lower():

            with st.expander(
                "🔄 View Rewritten Query"
            ):

                st.write(
                    rewritten_query
                )

        # ==================================================
        # SHOW SOURCES ONLY IF AVAILABLE
        # ==================================================

        if sources:

            with st.expander(
                "📚 View Sources"
            ):

                for source in sources:

                    st.write(
                        f"• {source}"
                    )