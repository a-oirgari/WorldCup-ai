import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


BASE_DIR = Path(__file__).resolve().parents[2]


PDF_PATH = BASE_DIR / "data" / "raw" / "FWC26_regulations_EN.pdf"
TEST_DATASET_PATH = BASE_DIR / "data" / "evaluation" / "test_dataset.json"
CHROMA_DIR = BASE_DIR / "storage" / "chroma_db"
RESULTS_PATH = BASE_DIR / "results" / "rag_evaluation.csv"


FIRST_PAGE = 8
LAST_PAGE = 72


CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
COLLECTION_NAME = "fwc26_regulations"


TOP_K = 4
SCORE_THRESHOLD = 0.60

# LLM (Groq)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")      # répond aux questions
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")  # note les réponses (RAGAS)
