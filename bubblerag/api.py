import asyncio
from typing import Dict, Optional

from information_extraction.index import build_knowledge_index
from bubblerag.embedding import OpenAIEmbedding
from bubblerag.llm import OpenAILLM
from bubblerag.bubble import BubbleRAGConfig, BubbleRAGEngine
from bubblerag.storage.milvus import MilvusVectorStorage


DEFAULT_LLM_MODEL_NAME = "qwen3-30b-a3b-instruct-2507"
DEFAULT_LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_EMB_MODEL_NAME = "Qwen/Qwen3-Embedding-8B"
DEFAULT_EMB_BASE_URL = "https://api.siliconflow.cn/v1"


class BubbleRAG:
    """High-level BubbleRAG API for indexing and querying a Milvus-backed KG."""

    def __init__(
        self,
        working_dir: str,
        llm: OpenAILLM,
        embedding: OpenAIEmbedding,
        config: Optional[BubbleRAGConfig] = None,
    ):
        self.working_dir = working_dir
        self.llm = llm
        self.embedding = embedding
        self.config = config or BubbleRAGConfig()
        self.vector_storage = MilvusVectorStorage(working_dir)
        self._engine = BubbleRAGEngine(self.vector_storage, self.llm, self.embedding, self.config)

    @classmethod
    def from_openai(
        cls,
        working_dir: str,
        llm_api_key: str,
        embedding_api_key: str,
        llm_model_name: str = DEFAULT_LLM_MODEL_NAME,
        llm_base_url: str = DEFAULT_LLM_BASE_URL,
        embedding_model_name: str = DEFAULT_EMB_MODEL_NAME,
        embedding_base_url: str = DEFAULT_EMB_BASE_URL,
        config: Optional[BubbleRAGConfig] = None,
    ):
        llm = OpenAILLM(
            model_name=llm_model_name,
            api_key=llm_api_key,
            base_url=llm_base_url,
        )
        embedding = OpenAIEmbedding(
            api_key=embedding_api_key,
            base_url=embedding_base_url,
            model_name=embedding_model_name,
        )
        return cls(
            working_dir=working_dir,
            llm=llm,
            embedding=embedding,
            config=config,
        )

    async def ainsert(
        self,
        corpus_file: str,
        batch_size: int = 16,
        max_concurrency: int = 5,
        corpus_limit: int = 0,
    ) -> Dict[str, float]:
        return await build_knowledge_index(
            dataset_path=corpus_file,
            vector_storage=self.vector_storage,
            llm=self.llm,
            embedding=self.embedding,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            corpus_limit=corpus_limit,
        )

    def insert(
        self,
        corpus_file: str,
        batch_size: int = 16,
        max_concurrency: int = 5,
        corpus_limit: int = 0,
    ) -> Dict[str, float]:
        return asyncio.run(
            self.ainsert(
                corpus_file=corpus_file,
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                corpus_limit=corpus_limit,
            )
        )

    def query(self, question: str, mode: str = "default") -> Dict[str, str]:
        return self._engine.query(question, mode=mode)
