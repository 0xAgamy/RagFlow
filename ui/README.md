# RAG Mini Streamlit UI

A Streamlit front-end for the FastAPI application in `src/`. It talks to the
backend over HTTP only — no backend code is imported.

## Run

1. Start the backend (API on port 8000, plus Postgres/Qdrant/MinIO/Redis and
   the Celery worker for the processing endpoints — see the main `README.md`
   / docker compose setup).
2. Install the UI dependencies and launch:

   ```bash
   pip install -r ui/requirements.txt
   streamlit run ui/streamlit_app.py
   ```

3. Open http://localhost:8501. Set the API base URL in the sidebar if the
   backend is not at `http://localhost:8000` (or set the `API_BASE_URL`
   environment variable before launching).

## What it calls

| UI tab | Endpoint |
|---|---|
| Upload | `POST /api/v1/data/upload/{project_id}` (multipart `file`) |
| Process & Index → Process only | `POST /api/v1/data/process/{project_id}` |
| Process & Index → Process & push | `POST /api/v1/data/process-and-push/{project_id}` |
| Process & Index → Index only | `POST /api/v1/nlp/index/push/{project_id}` |
| Search | `POST /api/v1/nlp/index/search/{project_id}` |
| Ask (RAG) | `POST /api/v1/nlp/index/ask/{project_id}` |
| Index info | `GET /api/v1/nlp/index/info/{project_id}` |
| Sidebar health check | `GET /api/v1/` |

Notes:

- Project ID is chosen once in the sidebar and used by every tab.
- Processing/indexing endpoints enqueue Celery tasks and return a task id
  immediately; the API has no task-status endpoint, so the UI shows the id
  rather than polling.
- In Process & Index, leaving **File ID** blank processes all files already
  uploaded to the project; entering the id returned by Upload processes only
  that file.
- The `/ask` response is read defensively: the API currently serializes the
  answer under the key `"answer "` (trailing space), so the UI accepts both
  `"answer "` and `"answer"`.
