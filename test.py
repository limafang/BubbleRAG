from bubblerag import BubbleRAG


WORKING_DIR = "runs/quickstart/kg"
CORPUS_FILE = "dataset/quickstart_corpus.json"
QUESTION = "Who leads the knowledge systems group at Arcadia AI?"

LLM_API_KEY = "your-llm-api-key"
LLM_MODEL_NAME = "your-chat-model"
LLM_BASE_URL = "https://your-llm-endpoint/v1"

EMB_API_KEY = "your-embedding-api-key"
EMB_MODEL_NAME = "your-embedding-model"
EMB_BASE_URL = "https://your-embedding-endpoint/v1"


rag = BubbleRAG.from_openai(
    working_dir=WORKING_DIR,
    llm_api_key=LLM_API_KEY,
    embedding_api_key=EMB_API_KEY,
    llm_model_name=LLM_MODEL_NAME,
    llm_base_url=LLM_BASE_URL,
    embedding_model_name=EMB_MODEL_NAME,
    embedding_base_url=EMB_BASE_URL,
)

summary = rag.insert(CORPUS_FILE, batch_size=3, max_concurrency=2)
print(summary)

result = rag.query(QUESTION)
print(result["answer"])
