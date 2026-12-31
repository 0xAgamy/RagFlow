"""Framework-free document/chunking concepts (Clean Architecture domain layer).

No web framework, ORM, or vendor/LangChain imports belong in this module:
infrastructure adapters map their types to these domain types at the boundary.
"""

from dataclasses import dataclass, field


@dataclass
class ChunkDocument:
    """A loaded document or split chunk, as the application layer sees it."""

    page_content: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkingOptions:
    chunk_size: int = 100
    overlap_size: int = 20

    def __post_init__(self):
        if self.chunk_size is None or self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if self.overlap_size is None or self.overlap_size < 0:
            raise ValueError("overlap_size must be a non-negative integer")
        if self.overlap_size > self.chunk_size:
            raise ValueError(
                "overlap_size must be smaller than or equal to chunk_size"
            )

    @classmethod
    def from_values(cls, chunk_size=None, overlap_size=None) -> "ChunkingOptions":
        return cls(
            chunk_size=100 if chunk_size is None else chunk_size,
            overlap_size=20 if overlap_size is None else overlap_size,
        )


@dataclass
class ChunkMetadata:
    """Per-chunk metadata stamped by the application service."""

    source: object = None
    project_id: object = None
    asset_id: object = None
    file_id: object = None
    chunkd_order: object = None

    def to_dict(self) -> dict:
        return {
            name: value
            for name, value in (
                ("source", self.source),
                ("project_id", self.project_id),
                ("asset_id", self.asset_id),
                ("file_id", self.file_id),
                ("chunkd_order", self.chunkd_order),
            )
            if value is not None
        }
