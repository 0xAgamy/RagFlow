from celery import Celery
from helpers.config import get_settings
from infrastructure.composition import build_dependencies
settings= get_settings()



async def get_setup_utils():
    deps = await build_dependencies(settings)
    return (
        deps.db_engine,
        deps.db_client,
        deps.llm_factory,
        deps.vector_factory,
        deps.storage_factory,
        deps.generation_client,
        deps.embedding_client,
        deps.vectordb_client,
        deps.template_parser,
        deps.storage_client,
    )




celery_app= Celery(
    "ragflow",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        "tasks.file_processing",
        "tasks.data_indexing",
        "tasks.process_workflow",
    ]
)

celery_app.conf.update(
    task_serializer=settings.CELERY_TASK_SERIALIZER,
    result_serializer=settings.CELERY_TASK_SERIALIZER,
    accept_content=[
        settings.CELERY_TASK_SERIALIZER
    ],
    task_acks_late= settings.CELERY_TASK_ACKS_LATE,
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    task_ignore_result=False,
    result_expires=3600,
    worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,


    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,
    worker_cancel_long_running_tasks_on_connection_loss=True,

    task_routes={
        "tasks.file_processing.process_project_file": {"queue": "file_processing"},
        "tasks.data_indexing.index_data_content": {"queue": "data_indexing"},
        "tasks.process_workflow.process_workflow": {"queue": "process"},


    }

    )

celery_app.conf.task_default_queue='default'
celery_app.conf.control_queue_exclusive = True
celery_app.conf.event_queue_exclusive = True