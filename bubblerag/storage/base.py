from abc import ABC, abstractmethod
from typing import List, Optional
from dataclasses import dataclass, field

@dataclass
class Entity:
    name: str
    description: str
    vector: Optional[List[float]] = None
    chunks_id: List[str] = field(default_factory=list)

@dataclass
class Relation:
    name: str
    vector: Optional[List[float]] = None
    
@dataclass
class Triple:
    head: str
    relation: str
    tail: str

@dataclass
class Chunk:
    chunk_id: str
    text: str
    vector: Optional[List[float]] = None

class BaseGraphStorage(ABC):
    @abstractmethod
    def insert(self, entity: Entity):
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, k: int) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def update(self, text: str):
        raise NotImplementedError

    @abstractmethod
    def delete(self, text: str):
        raise NotImplementedError

class BaseVectorStorage(ABC):
    pass

class BaseTree(ABC):
    @abstractmethod
    def insert(self, text: str):
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, k: int) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def update(self, text: str):
        raise NotImplementedError

    @abstractmethod
    def delete(self, text: str):
        raise NotImplementedError
