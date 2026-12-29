from __future__ import annotations

import pytest
from pydantic import ValidationError

import os

from helpers.config import Settings


def test_settings_load_deterministic_test_environment():
    settings = Settings()

    assert settings.APP_NAME == "RagFlow-test"
    assert settings.FILE_ALLOWED_TYPES == ["text/plain", "application/pdf"]
    assert settings.EMBEDING_MODEL_ID == "test-embedding-model"
    assert settings.EMBEDDING_MODEL_SIZE == 384
    assert settings.POSTGRES_MAIN_DATABASE == "rag_test"


def test_settings_report_missing_required_configuration(monkeypatch: pytest.MonkeyPatch):
    required = [
        "APP_NAME",
        "APP_VERSION",
        "FILE_ALLOWED_TYPES",
        "FILE_MAX_SIZE",
        "FILE_DEFAULT_CHUNK_SIZE",
        "GENERATION_BACKEND",
        "EMBEDDING_BACKEND",
        "VECTOR_DB_BACKEND",
        "VECTR_DB_PATH",
        "VECTOR_DB_DISTANCE_METHOD",
        "DEFAULT_LANGUAGE",
        "POSTGRES_USERNAME",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_MAIN_DATABASE",
        "STORAGE_PROVIDER",
        "MINIO_ENDPOINT",
        "MINIO_ROOT_USER",
        "MINIO_ROOT_PASSWORD",
        "MINIO_BUCKET_NAME",
        "MINIO_SECURE",
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
        "CELERY_TASK_SERIALIZER",
        "CELERY_TASK_TIME_LIMIT",
        "CELERY_WORKER_CONCURRENCY",
    ]
    for name in required:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_keep_langchain_migration_env_vars_compatible(monkeypatch):
    # Phase 0 characterization (PLAN.md): the env var names and types the
    # LangChain/LangGraph factory wiring will consume must not change.
    for name, value in os.environ.items():
        monkeypatch.setenv(name, value)

    overrides = {
        "GENERATION_BACKEND": "OPENAI",
        "EMBEDDING_BACKEND": "COHERE",
        "GENERATION_MODEL_ID": "generation-model-x",
        # Legacy spelling (EMBEDING_) is part of the current contract.
        "EMBEDING_MODEL_ID": "embedding-model-y",
        "EMBEDDING_MODEL_SIZE": "768",
        "DEFAULT_GENERATION_TEMPERATURE": "0.7",
        "DEFAULT_GENERATION_MAX_OUTPUT_TOKENS": "321",
        "DEFAULT_INPUT_MAX_CHARACTERS": "999",
        "VECTOR_DB_BACKEND": "QDRANT",
        # Legacy spelling (VECTR_) is part of the current contract.
        "VECTR_DB_PATH": "qdrant_db",
        "VECTOR_DB_DISTANCE_METHOD": "COSINE",
        "VECTOR_DB_PGVEC_INDEX_THRESHOLD": "25",
        "MINIO_SECURE": "true",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)

    settings = Settings(_env_file=None)

    assert settings.GENERATION_BACKEND == "OPENAI"
    assert settings.EMBEDDING_BACKEND == "COHERE"
    assert settings.GENERATION_MODEL_ID == "generation-model-x"
    assert settings.EMBEDING_MODEL_ID == "embedding-model-y"
    assert settings.EMBEDDING_MODEL_SIZE == 768
    assert settings.DEFAULT_GENERATION_TEMPERATURE == 0.7
    assert settings.DEFAULT_GENERATION_MAX_OUTPUT_TOKENS == 321
    assert settings.DEFAULT_INPUT_MAX_CHARACTERS == 999
    assert settings.VECTOR_DB_BACKEND == "QDRANT"
    assert settings.VECTR_DB_PATH == "qdrant_db"
    assert settings.VECTOR_DB_DISTANCE_METHOD == "COSINE"
    assert settings.VECTOR_DB_PGVEC_INDEX_THRESHOLD == 25
    assert settings.MINIO_SECURE is True
