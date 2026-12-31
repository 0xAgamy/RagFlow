from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from langchain_core.documents import Document

from controllers.DataController import DataController
from controllers.ProcessController import ProcessController
from controllers.ProjectController import ProjectController


class FakeUpload:
    def __init__(self, content_type: str, size: int, filename: str = "file.txt"):
        self.content_type = content_type
        self.size = size
        self.filename = filename


def test_validate_uploaded_file_accepts_allowed_type(
    test_settings: SimpleNamespace,
):
    controller = DataController()

    is_valid, signal = controller.validate_uploaded_file(
        FakeUpload("text/plain", size=10)
    )

    assert is_valid is True
    assert signal == "file_uploaded_successfully"


def test_validate_uploaded_file_rejects_unknown_type(
    test_settings: SimpleNamespace,
):
    controller = DataController()

    is_valid, signal = controller.validate_uploaded_file(
        FakeUpload("application/zip", size=1)
    )

    assert is_valid is False
    assert signal == "file_type_not_supported"


def test_validate_uploaded_file_rejects_files_over_limit(
    test_settings: SimpleNamespace,
):
    controller = DataController()
    # FILE_MAX_SIZE is expressed in MiB by DataController.
    too_large = (test_settings.FILE_MAX_SIZE * controller.size_scale) + 1

    is_valid, signal = controller.validate_uploaded_file(
        FakeUpload("application/pdf", size=too_large)
    )

    assert is_valid is False
    assert signal == "file_size_exceeded"


def test_validate_uploaded_file_accepts_file_at_limit(
    test_settings: SimpleNamespace,
):
    controller = DataController()
    max_size = test_settings.FILE_MAX_SIZE * controller.size_scale

    is_valid, signal = controller.validate_uploaded_file(
        FakeUpload("text/plain", size=max_size)
    )

    assert is_valid is True
    assert signal == "file_uploaded_successfully"


def test_get_clean_filename_removes_unsafe_characters(
    test_settings: SimpleNamespace,
):
    controller = DataController()

    cleaned = controller.get_clean_filename("  quarterly report (final).txt  ")

    assert cleaned == "quarterlyreportfinal.txt"
    assert "/" not in cleaned
    assert "\\" not in cleaned


def test_generate_unique_filepath_avoids_an_existing_name(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    controller = DataController()
    keys = iter(["first", "second"])
    monkeypatch.setattr(
        controller,
        "generate_random_string",
        lambda length=12: next(keys),
    )

    first_path = isolated_project_path / "first_report.txt"
    first_path.write_text("existing")

    path, filename = controller.generate_unique_filepath(
        original_name="report.txt",
        project_id="1",
    )

    assert Path(path) == isolated_project_path / "second_report.txt"
    assert filename == "second_report.txt"


def test_project_path_is_created_under_configured_files_directory(
    test_settings: SimpleNamespace,
    tmp_path: Path,
):
    controller = ProjectController()
    controller.files_dir = str(tmp_path)

    path = Path(controller.get_project_path(42))

    assert path == tmp_path / "42"
    assert path.is_dir()


def test_database_path_is_created_under_configured_database_directory(
    test_settings: SimpleNamespace,
    tmp_path: Path,
):
    from controllers.BaseController import BaseController

    controller = BaseController()
    controller.database_dir = str(tmp_path)

    path = Path(controller.get_database_path("vector_store"))

    assert path == tmp_path / "vector_store"
    assert path.is_dir()


def test_process_file_loader_decodes_content_and_preserves_source(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    controller = ProcessController(project_id="1")

    documents = controller.get_file_loader(
        b"Hello, RAG!\nSecond line.",
        source="documents/notes.txt",
    )

    assert len(documents) == 1
    assert documents[0].page_content == "Hello, RAG!\nSecond line."
    assert documents[0].metadata == {"source": "documents/notes.txt"}


def test_process_file_loader_loads_pdf_and_preserves_source(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    import fitz

    controller = ProcessController(project_id="1")
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Hello PDF")
    content = pdf.tobytes()
    pdf.close()

    documents = controller.get_file_loader(
        content,
        source="documents/notes.pdf",
    )

    assert documents is not None
    assert len(documents) == 1
    assert "Hello PDF" in documents[0].page_content
    assert documents[0].metadata["source"] == "documents/notes.pdf"


def test_process_file_loader_returns_none_for_unsupported_extension(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    controller = ProcessController(project_id="1")

    assert (
        controller.get_file_loader(b"data", source="documents/notes.docx") is None
    )


def test_process_file_content_returns_no_chunks_for_empty_input(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    controller = ProcessController(project_id="1")

    assert controller.process_file_content([]) == []


def test_process_file_content_splits_documents_using_chunk_size(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    controller = ProcessController(project_id="1")
    documents = [
        Document(
            page_content="one two three four five six seven eight nine ten",
            metadata={"source": "notes.txt"},
        )
    ]

    chunks = controller.process_file_content(
        file_content=documents,
        chunk_size=20,
        overlap_size=0,
    )

    assert [chunk.page_content for chunk in chunks] == [
        "one two three four",
        "five six seven",
        "eight nine ten",
    ]
    assert all(chunk.metadata["source"] == "notes.txt" for chunk in chunks)
    assert [chunk.metadata["chunkd_order"] for chunk in chunks] == [1, 2, 3]
    assert all(chunk.metadata["project_id"] == "1" for chunk in chunks)


def test_process_file_content_honours_overlap_and_preserves_metadata(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    # Phase 1 task 3 (PLAN.md): replaced the Phase 0 characterization that
    # pinned the old simple splitter ignoring overlap and dropping metadata.
    controller = ProcessController(project_id="1")
    documents = [
        Document(
            page_content="one two three four five six seven eight nine ten",
            metadata={"source": "notes.txt", "project_id": 3},
        )
    ]

    without_overlap = controller.process_file_content(
        file_content=documents,
        chunk_size=20,
        overlap_size=0,
    )
    with_overlap = controller.process_file_content(
        file_content=documents,
        chunk_size=20,
        overlap_size=10,
        asset_id=11,
        file_id="documents/notes.txt",
    )

    assert [chunk.page_content for chunk in without_overlap] == [
        "one two three four",
        "five six seven",
        "eight nine ten",
    ]
    # Overlap is honoured: repeated content appears across chunk boundaries.
    assert [chunk.page_content for chunk in with_overlap] == [
        "one two three four",
        "four five six seven",
        "six seven eight",
        "eight nine ten",
    ]
    # Source document metadata is preserved on every chunk; project_id is
    # stamped from the controller and chunkd_order is 1-based per chunk.
    assert [chunk.metadata for chunk in without_overlap] == [
        {"source": "notes.txt", "project_id": "1", "chunkd_order": 1},
        {"source": "notes.txt", "project_id": "1", "chunkd_order": 2},
        {"source": "notes.txt", "project_id": "1", "chunkd_order": 3},
    ]
    # asset_id/file_id are propagated when the caller supplies them.
    assert with_overlap[0].metadata == {
        "source": "notes.txt",
        "project_id": "1",
        "asset_id": 11,
        "file_id": "documents/notes.txt",
        "chunkd_order": 1,
    }
    assert [chunk.metadata["chunkd_order"] for chunk in with_overlap] == [1, 2, 3, 4]


def test_get_file_extension_returns_suffix_including_dot(
    test_settings: SimpleNamespace,
    isolated_project_path: Path,
):
    controller = ProcessController(project_id="1")

    assert controller.get_file_extension("document.txt") == ".txt"
    assert controller.get_file_extension("document") == ""
