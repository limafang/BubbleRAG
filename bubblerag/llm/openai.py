from openai import OpenAI, AsyncOpenAI
from typing import List, Dict
from bubblerag.llm.base import BaseLLM


class OpenAILLM(BaseLLM):
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=base_url)

    def predict(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            extra_body={"enable_thinking": False},
        )
        return response.choices[0].message.content

    def chat(self, prompt: str, history: List[Dict[str, str]]) -> str:
        messages = history + [{"role": "user", "content": prompt}]
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=0
        )
        return response.choices[0].message.content

    async def async_predict(self, prompt: str) -> str:
        response = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content

    async def async_chat(self, prompt: str, history: List[Dict[str, str]]) -> str:
        messages = history + [{"role": "user", "content": prompt}]
        response = await self.async_client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=0
        )
        return response.choices[0].message.content
