"""LangChain document adapters (infrastructure layer).

Implements the application document ports using LangChain loaders and the
recursive character splitter, mapping between LangChain `Document`s and
framework-free domain `ChunkDocument`s at this boundary.
"""

import os
from tempfile import NamedTemporaryFile

from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from domain.documents import ChunkDocument, ChunkingOptions
from models.enums.ProcessingEnum import ProcessingEnum


class LangChainDocumentLoader:
    """Loads txt/pdf bytes via a temp file, preserving the original source."""

    def load(self, content: bytes, source: str):
        file_ext = os.path.splitext(source)[-1].lower() if source else ""
        if file_ext not in (ProcessingEnum.TXT.value, ProcessingEnum.PDF.value):
            return None

        tmp_path = None
        try:
            with NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                tmp_file.write(content)
                tmp_path = tmp_file.name

            if file_ext == ProcessingEnum.TXT.value:
                documents = TextLoader(tmp_path, encoding="utf-8").load()
            else:
                documents = PyMuPDFLoader(tmp_path).load()
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass

        return [
            ChunkDocument(
                page_content=document.page_content,
                metadata={**document.metadata, "source": source},
            )
            for document in documents
        ]


class LangChainDocumentSplitter:
    def split(self, documents, options: ChunkingOptions):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=options.chunk_size,
            chunk_overlap=options.overlap_size,
        )
        langchain_documents = [
            LangChainDocument(
                page_content=document.page_content,
                metadata=dict(document.metadata or {}),
            )
            for document in documents
        ]
        return [
            ChunkDocument(
                page_content=document.page_content,
                metadata=dict(document.metadata or {}),
            )
            for document in splitter.split_documents(langchain_documents)
        ]
