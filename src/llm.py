from langchain_groq import (
    ChatGroq
)

from src.config import (
    GROQ_API_KEY
)

def load_llm():

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant"
    )

    return llm