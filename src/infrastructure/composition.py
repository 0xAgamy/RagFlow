"""Composition root (infrastructure layer).

The single place that constructs concrete adapters/clients and injects
them into the application. Imported only by the two process entry points
(`main.py` for the API, `celery_app.py` for workers), replacing the
previously duplicated wiring in `startup_span` / `get_setup_utils`.
"""

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from helpers.config import get_settings
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.templates.template_parser import TemplateParser
from stores.storage.StorageProviderFactory import StorageFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory


@dataclass
class AppDependencies:
    settings: object
    db_engine: object
    db_client: object
    storage_factory: object
    storage_client: object
    llm_factory: object
    generation_client: object
    embedding_client: object
    vector_factory: object
    vectordb_client: object
    template_parser: object


async def build_dependencies(settings=None) -> AppDependencies:
    settings = settings if settings is not None else get_settings()

    postgres_conn = (
        f"postgresql+asyncpg://{settings.POSTGRES_USERNAME}:{settings.POSTGRES_PASSWORD}"
        f"@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_MAIN_DATABASE}"
    )
    db_engine = create_async_engine(postgres_conn)
    db_client = sessionmaker(
        db_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    storage_factory = StorageFactory(settings)
    storage_client = storage_factory.create()

    llm_factory = LLMProviderFactory(settings)
    generation_client = llm_factory.create(provider=settings.GENERATION_BACKEND)
    generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)

    embedding_client = llm_factory.create(provider=settings.EMBEDDING_BACKEND)
    embedding_client.set_embedding_model(
        model_id=settings.EMBEDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )

    vector_factory = VectorDBProviderFactory(config=settings, db_client=db_client)
    vectordb_client = vector_factory.create(provider=settings.VECTOR_DB_BACKEND)
    await vectordb_client.connect()

    template_parser = TemplateParser(language=settings.DEFAULT_LANGUAGE)

    return AppDependencies(
        settings=settings,
        db_engine=db_engine,
        db_client=db_client,
        storage_factory=storage_factory,
        storage_client=storage_client,
        llm_factory=llm_factory,
        generation_client=generation_client,
        embedding_client=embedding_client,
        vector_factory=vector_factory,
        vectordb_client=vectordb_client,
        template_parser=template_parser,
    )
