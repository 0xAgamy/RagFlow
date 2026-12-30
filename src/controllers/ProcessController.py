from .BaseController import BaseController
from .ProjectController import ProjectController

from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models import ProcessingEnum
import os
from tempfile import NamedTemporaryFile
from typing import List

class ProcessController(BaseController):
    def __init__(self,project_id:str):
        super().__init__()  
        self.project_id= project_id
        self.project_path= ProjectController().get_project_path(project_id=project_id)


    def get_file_extension(self, file_id:str):
        return os.path.splitext(file_id)[-1]


    def get_file_loader(self,content,source):
        file_ext = self.get_file_extension(file_id=source).lower() if source else ""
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

        for document in documents:
            document.metadata["source"] = source

        return documents

    def process_file_content(self,file_content:list,
                              chunk_size:int=100,
                                overlap_size:int=20):

        if chunk_size is None:
            chunk_size = 100
        if overlap_size is None:
            overlap_size = 20

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap_size,
        )

        return splitter.split_documents(file_content)


    def process_simpler_splitter(self,
                                 texts:List[str],metadatas:List[dict],chunk_size:int,
                                 splitter_tage:str="\n"):
        full_text= " ".join(texts)

        lines= [doc.strip() for doc in full_text.split(splitter_tage) if len(doc.strip()) > 1]

        chunks= []
        current_chunks= ""

        for line in lines:
            current_chunks += line+ splitter_tage
            if len(current_chunks) >= chunk_size:
                chunks.append(Document(
                    page_content=current_chunks.strip(),
                    metadata= {}
                ))

                current_chunks= ""
            
        if len(current_chunks) >0:
                chunks.append(Document(
                    page_content=current_chunks.strip(),
                    metadata= {}
                ))

        return chunks