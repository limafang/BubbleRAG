from openai import OpenAI
import os
import numpy as np
from typing import List
from bubblerag.embedding.base import BaseEmbedding
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import openai


class OpenAIEmbedding(BaseEmbedding):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None
    ):
        if model_name is None:
            model_name = os.environ.get("EMB_MODEL_NAME")
        self.model_name = model_name
        if api_key is None:
            api_key = os.environ.get("EMB_API_KEY")
        if base_url is None:
            base_url = os.environ.get("EMB_BASE_URL")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), retry=retry_if_exception_type(openai.OpenAIError))
    def embed(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(
            input=text,
            model=self.model_name,
            dimensions=4096,
        )
        return np.array(response.data[0].embedding)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), retry=retry_if_exception_type(openai.OpenAIError))
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            input=texts,
            model=self.model_name,
            dimensions=4096,
        )   
        return [d.embedding for d in response.data]
