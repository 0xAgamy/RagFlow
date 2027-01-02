from fastapi import FastAPI, APIRouter,Depends,Request, status
from fastapi.responses import JSONResponse
import logging
from routes.schemes.nlp import PushRequest, SearchRequest
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from models.enums.ResponseEnum import ResponseSignal
from controllers import NLPController
from tqdm.auto import  tqdm
from tasks.data_indexing import index_data_content
logger= logging.getLogger("uvicorn.error")
nlp_router=APIRouter(
    prefix="/api/v1/nlp",
    tags=['api_v1','nlp']
)


async def get_project_model(request: Request):
    return await ProjectModel.create_instance(
        db_client=request.app.db_client
    )


def get_nlp_controller(request: Request):
    return NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser
    )

@nlp_router.post("/index/push/{project_id}")
async def index_project(request:Request, project_id:int,push_request:PushRequest):
    task= index_data_content.delay(
            project_id=project_id,
            do_reset=push_request.do_reset
    )
    return JSONResponse(
            content={
                "signal": ResponseSignal.PROCESSING_SUCCESS.value,
                "task_id":task.id
            }
        )

@nlp_router.get("/index/info/{project_id}")
async def get_project_index_info(project_id:int,
                                 project_model=Depends(get_project_model),
                                 nlp_controller=Depends(get_nlp_controller)):

    project= await project_model.get_project_or_create_one(
        project_id=project_id
    )

    collection_info= await nlp_controller.get_vector_db_collection_info(
        project=project
    )
    return JSONResponse(
        content={
            "signal": ResponseSignal.VECTOR_DB_COLLECTION_RETRIEVED.value,
            "collection_info":collection_info
        }
    )


@nlp_router.post("/index/search/{project_id}")
async def search_index(project_id:int, search_request:SearchRequest,
                       project_model=Depends(get_project_model),
                       nlp_controller=Depends(get_nlp_controller)):

    project= await project_model.get_project_or_create_one(
        project_id=project_id
    )

    results=await nlp_controller.search_vector_db_collection(
        project=project,
        text=search_request.text,
        limit=search_request.limit
    )

    if not results:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.VECTOR_SEARCH_ERROR.value
            }
        )
    
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "signal": ResponseSignal.VECTOR_SEARCH_SUCCESS.value,
            
            "search_results": [res.model_dump() for res in results]
        }
    )



@nlp_router.post("/index/ask/{project_id}")
async def ask(project_id:int, search_request:SearchRequest,
              project_model=Depends(get_project_model),
              nlp_controller=Depends(get_nlp_controller)):

    project= await project_model.get_project_or_create_one(
        project_id=project_id
    )

    answer, prompt, chat_history=await nlp_controller.answer_rag_question(
        project=project,
        query=search_request.text,
        limit=search_request.limit  
    )
    
    if not answer:
        return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "signal": ResponseSignal.RAG_ANSWER_ERROR.value
        }
    )


    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "signal": ResponseSignal.RAG_ANSWER_SUCCESS.value,  
            "answer ": answer,
            "full_prompt":prompt,
            "chat_history": chat_history

        }
    )

