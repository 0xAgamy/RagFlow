"""Application-layer ports for the document pipeline.

Infrastructure adapters implement these protocols; application services
depend only on the ports and on domain types.
"""

from typing import Protocol, Sequence

from application.dtos import ChatMessageDTO
from domain.documents import ChunkDocument, ChunkingOptions


class DocumentLoaderPort(Protocol):
    def load(self, content: bytes, source: str):
        """Load stored bytes into domain documents, or None if unsupported."""
        ...


class DocumentSplitterPort(Protocol):
    def split(
        self, documents: Sequence[ChunkDocument], options: ChunkingOptions
    ) -> list[ChunkDocument]:
        ...


class EmbeddingsPort(Protocol):
    embedding_size: object

    async def embed_documents(
        self, texts: Sequence[str]
    ) -> list[list[float]]:
        ...

    async def embed_query(self, text: str) -> list[float]:
        ...


class ChatPort(Protocol):
    async def agenerate(
        self,
        messages: Sequence[ChatMessageDTO],
        *,
        max_output_tokens: int = None,
        temperature: float = None,
    ) -> str:
        ...
