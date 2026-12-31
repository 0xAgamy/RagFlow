from .BaseController import BaseController
from .ProjectController import ProjectController

from application.document_service import DocumentService
from domain.documents import ChunkingOptions
from infrastructure.documents import (
    LangChainDocumentLoader,
    LangChainDocumentSplitter,
)
import os


class ProcessController(BaseController):
    """Facade over the application DocumentService (see PLAN.md Phase 1).

    Kept for existing callers/imports until the Phase 7 folder restructure;
    loading/splitting itself lives in infrastructure adapters behind
    application ports, orchestrated by `application.document_service`.
    """

    def __init__(self, project_id: str):
        super().__init__()
        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)
        self.document_service = DocumentService(
            loader=LangChainDocumentLoader(),
            splitter=LangChainDocumentSplitter(),
        )


    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]


    def get_file_loader(self, content, source):
        return self.document_service.load_documents(content, source)


    def process_file_content(self, file_content: list,
                              chunk_size: int = 100,
                                overlap_size: int = 20,
                                asset_id=None,
                                file_id=None):
        options = ChunkingOptions.from_values(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
        )
        return self.document_service.process_documents(
            file_content,
            options,
            project_id=self.project_id,
            asset_id=asset_id,
            file_id=file_id,
        )
