from fastapi import FastAPI
from contextlib import asynccontextmanager


from infrastructure.composition import build_dependencies
from routes import base, data, nlp

from utils.metrics import setup_metrics


async def startup_span(app: FastAPI):
    deps = await build_dependencies()

    app.db_engine = deps.db_engine
    app.db_client = deps.db_client
    app.storage_client = deps.storage_client
    app.generation_client = deps.generation_client
    app.embedding_client = deps.embedding_client
    app.vectordb_client = deps.vectordb_client
    app.template_parser = deps.template_parser


async def shutdown_span(app: FastAPI):
    await app.db_engine.dispose()
    await app.vectordb_client.disconnect()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await startup_span(app)
    yield
    await shutdown_span(app)


app = FastAPI(lifespan=lifespan)
setup_metrics(app=app)
app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(nlp.nlp_router)
