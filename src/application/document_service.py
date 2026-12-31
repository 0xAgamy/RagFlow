"""Document use-case service: load stored bytes, split, stamp metadata."""

from domain.documents import ChunkMetadata, ChunkingOptions
from application.ports import DocumentLoaderPort, DocumentSplitterPort


class DocumentService:
    def __init__(
        self,
        loader: DocumentLoaderPort,
        splitter: DocumentSplitterPort,
    ):
        self.loader = loader
        self.splitter = splitter

    def load_documents(self, content: bytes, source: str):
        return self.loader.load(content, source)

    def process_documents(
        self,
        documents,
        options: ChunkingOptions,
        *,
        project_id=None,
        asset_id=None,
        file_id=None,
    ):
        chunks = self.splitter.split(documents, options)

        for index, chunk in enumerate(chunks):
            metadata = ChunkMetadata(
                source=chunk.metadata.get("source"),
                project_id=project_id,
                asset_id=asset_id,
                file_id=file_id,
                chunkd_order=index + 1,
            )
            chunk.metadata.update(metadata.to_dict())

        return chunks

    def load_and_split(
        self,
        content: bytes,
        source: str,
        options: ChunkingOptions,
        *,
        project_id=None,
        asset_id=None,
        file_id=None,
    ):
        documents = self.load_documents(content, source)
        if documents is None:
            return None
        return self.process_documents(
            documents,
            options,
            project_id=project_id,
            asset_id=asset_id,
            file_id=file_id,
        )
