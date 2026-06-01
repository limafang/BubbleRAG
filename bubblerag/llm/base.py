from typing import List, Dict
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    @abstractmethod
    def predict(self, prompt: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def chat(self, prompt: str, history: List[Dict[str, str]]) -> str:
        raise NotImplementedError
