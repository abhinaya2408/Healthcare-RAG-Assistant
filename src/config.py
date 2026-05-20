import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY"
)

VECTOR_DB_PATH = "vectorstore"

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 200

TOP_K = 5

SIMILARITY_THRESHOLD = 5.0