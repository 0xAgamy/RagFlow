"""Phase 1 Clean Architecture slice: domain types + application service."""

import pytest

from application.document_service import DocumentService
from domain.documents import ChunkDocument, ChunkMetadata, ChunkingOptions


def test_chunking_options_defaults_and_validation():
    assert ChunkingOptions.from_values() == ChunkingOptions(100, 20)
    assert ChunkingOptions.from_values(chunk_size=None, overlap_size=None) == (
        ChunkingOptions(100, 20)
    )

    with pytest.raises(ValueError, match="chunk_size"):
        ChunkingOptions(chunk_size=0)
    with pytest.raises(ValueError, match="overlap_size"):
        ChunkingOptions(chunk_size=10, overlap_size=11)


def test_chunk_metadata_to_dict_omits_unset_fields():
    assert ChunkMetadata().to_dict() == {}
    assert ChunkMetadata(source="a.txt", chunkd_order=2).to_dict() == {
        "source": "a.txt",
        "chunkd_order": 2,
    }


class FakeLoader:
    def __init__(self, documents):
        self.documents = documents

    def load(self, content, source):
        return self.documents


class FakeSplitter:
    def split(self, documents, options):
        assert options.chunk_size == 20
        return [
            ChunkDocument("one", {"source": "a.txt"}),
            ChunkDocument("two", {"source": "a.txt", "page": 3}),
        ]


def test_document_service_stamps_metadata_and_propagates_none_from_loader():
    service = DocumentService(
        loader=FakeLoader([ChunkDocument("one two", {"source": "a.txt"})]),
        splitter=FakeSplitter(),
    )

    chunks = service.load_and_split(
        b"one two",
        "a.txt",
        ChunkingOptions(chunk_size=20, overlap_size=5),
        project_id=7,
        asset_id=11,
        file_id="a.txt",
    )

    assert [chunk.metadata for chunk in chunks] == [
        {
            "source": "a.txt",
            "project_id": 7,
            "asset_id": 11,
            "file_id": "a.txt",
            "chunkd_order": 1,
        },
        {
            "source": "a.txt",
            "page": 3,
            "project_id": 7,
            "asset_id": 11,
            "file_id": "a.txt",
            "chunkd_order": 2,
        },
    ]

    missing_service = DocumentService(loader=FakeLoader(None), splitter=FakeSplitter())
    assert (
        missing_service.load_and_split(
            b"x", "a.txt", ChunkingOptions()
        )
        is None
    )
