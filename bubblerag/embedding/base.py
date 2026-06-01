from abc import ABC, abstractmethod
import numpy as np
from typing import List


class BaseEmbedding(ABC):
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError
