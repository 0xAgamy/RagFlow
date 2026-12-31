"""Application-layer ports for the document pipeline.

Infrastructure adapters implement these protocols; application services
depend only on the ports and on domain types.
"""

from typing import Protocol, Sequence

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
