# PLAN.md — Migrate to LangChain / LangGraph

Branch: `lang-change` (branched from `main` at `647be0d`, the PR #2 merge commit)
Goal: incrementally replace hand-rolled functionality with LangChain (loaders,
splitters, embeddings, chat models, vector stores, retrievers, prompt/RAG
chains) and LangGraph (ingestion and query workflows), without changing the
public API surface unless a phase explicitly says so.

## Principles

- [ ] No big-bang rewrite: one phase = one PR, `main` stays green between phases
- [ ] Keep FastAPI routes, request/response schemas, and `ResponseSignal`
      values stable during migration (notably `routes/data.py` and `routes/nlp.py`)
- [ ] Keep infrastructure custom: Postgres/SQLAlchemy models, Alembic, MinIO
      storage, and Celery as the outer task executor stay as-is; LangChain and
      LangGraph replace the AI/data-processing layers above them
- [ ] Preserve behaviour with adapter/shim layers first, cut over, then delete
      the old implementation in the cleanup phase
- [ ] Every phase ships tests (fakes for LLM/embeddings/vector DB, following the
      existing patterns in `src/tests/`) and passes the full suite before merge
- [ ] Existing collections/data are treated as disposable: changing chunking,
      payload schema, or embeddings requires a re-index (see Phase 8)

## Current state (migration targets)

| Area | Today | Target |
|---|---|---|
| Document loading | `langchain_core.documents.Document` adopted (task 1); real `TextLoader`/`PyMuPDFLoader` via temp file in `get_file_loader` (task 2), original `source` preserved in metadata | LangChain loaders producing `langchain_core.documents.Document` |
| Chunking | `RecursiveCharacterTextSplitter` via infrastructure adapter behind application port (tasks 3, 8); `process_file_content` stamps `source`/`project_id`/`asset_id`/`file_id`/`chunkd_order` per chunk (task 4); custom splitter deleted (task 7) | `RecursiveCharacterTextSplitter` honouring `chunk_size`/`overlap_size`, metadata propagated |
| Embeddings/generation | LangChain-backed providers behind `LLMProviderFactory` exposing `.chat_model`/`.embeddings` (task 1); `NLPController` migrated to async LC calls with `SystemMessage`/`HumanMessage` (tasks 2–5, Cohere input types preserved, no caller-history mutation); sync provider surface remains as shim until the Phase 2 cleanup task | LangChain `Embeddings` + chat models (`ainvoke`), factory returns LC objects |
| Prompt templates | `TemplateParser` over `string.Template` locale files (`en`/`ar`) | `ChatPromptTemplate` built from the same locale strings |
| Vector DB | Custom async `VectorDBInterface` with `QdrantDBProvider` / `PgVectorProvider`; collection name `collection_{embedding_size}_{project_id}`; point/record ids = chunk ids | LangChain `VectorStore` implementations (or adapters) exposing retrievers; same naming/id conventions |
| RAG answering | `NLPController.answer_rag_question` manually embeds, searches, concatenates prompts, calls `generate_text` | LCEL/Runnable chain: retriever → context assembly → prompt → LLM |
| Ingestion workflow | Celery chain in `tasks/process_workflow.py` (`process_project_file` → `push_after_process_task` → inline `_index_data_content` paging loop) | LangGraph `StateGraph` with explicit nodes/conditional edges, run inside a Celery task |
| Query workflow | Direct controller calls in `routes/nlp.py` (`search_index`, `ask`) | LangGraph graph (Phase 6, optional/stretch) |

Already present: `langchain==1.2.15`, `langchain-community`, `langchain-text-splitters`
in `src/requirements.txt`. Phase 0 pinned `langgraph` and the provider
packages (`langchain-openai`, `langchain-cohere`, `langchain-qdrant`);
`langchain-postgres` was deliberately not added (custom adapter decision).

---

## Phase 0 — Baseline, decisions, and safety net

- [x] Record current behaviour with characterization tests where coverage is thin:
      chunking output for a known text file, `answer_rag_question` prompt
      assembly, process-and-push task result payloads
- [x] Decide and pin LangChain 1.x package versions (split packages):
      `langgraph`, `langchain-openai`, `langchain-cohere`, `langchain-qdrant`,
      and whether PGVector uses `langchain-postgres` or a custom adapter
- [x] Decide the vector-store strategy per backend (official LC store vs.
      wrapping the existing providers in a `VectorStore` adapter), including
      payload-schema and point-id compatibility with existing collections
- [x] Decide the LangGraph/Celery boundary: recommended — Celery remains the
      broker/executor, one task invokes the graph; LangGraph checkpointer only
      if resumability is required (defer otherwise)
- [x] Confirm config compatibility: existing env vars (`GENERATION_BACKEND`,
      `EMBEDDING_BACKEND`, `*_MODEL_ID`, temperatures, `VECTOR_DB_*`) keep
      working unchanged through the migration
- [x] Add `langgraph` and chosen provider packages to `src/requirements.txt`
      (unused yet) and verify CI installs cleanly

Exit criteria: decisions written down (this file updated), pins in
requirements, characterization tests green.

### Phase 0 decisions (2026-09-30)

- **Package pins** (added to `src/requirements.txt`, unused until Phase 1+;
  verified to resolve and import together, full suite green):
  `langgraph==1.1.10` (`langchain==1.2.15` requires `langgraph>=1.1.5,<1.2.0`),
  `langchain-openai==1.3.2` (accepts the pinned `openai==2.33.0`),
  `langchain-cohere==0.6.0`, `langchain-qdrant==1.1.0` (1.2.0 caps
  `qdrant-client<1.16.0`, conflicting with the pinned `qdrant_client==1.17.1`).
  `langchain-postgres` is **not** added (see vector-store decision below).
- **Cohere SDK downgraded** `cohere==6.1.0` → `cohere==5.21.1`: every
  `langchain-cohere` release requires `cohere>=5.18.0,<6.0.0`, so 6.1.0 cannot
  co-resolve. `cohere.ClientV2` (used by the current `CoHereProvider`) is
  present in 5.21.1 and the existing suite passes on it; Phase 2 removes the
  direct SDK dependency anyway.
- **Vector stores**: Qdrant uses the official `langchain-qdrant`
  `QdrantVectorStore` (Phase 3), preserving collection naming
  `collection_{embedding_size}_{project_id}` and point ids = chunk ids via
  `aadd_documents(ids=...)`; its payload handling differs from today's
  `{"text", "metadata"}` payloads, so existing collections are re-indexed
  (Phase 8). PGVector uses a **custom `VectorStore` adapter over the existing
  `PgVectorProvider`**, not `langchain-postgres`: the existing per-project
  tables (`collection_*` names, `chunk_id` FK to `chunks`, JSONB metadata)
  and the app's asyncpg/SQLAlchemy `sessionmaker` wiring must be preserved,
  whereas `langchain-postgres` manages its own schema/collections over a
  separate psycopg pool.
- **LangGraph/Celery boundary**: Celery stays the broker/executor. In Phase 5
  one Celery task `ainvoke`s the compiled ingestion graph and translates
  graph state back to today's task payloads. **No checkpointer initially**
  (deferred; revisit with a Postgres saver only if resumable runs are needed).
- **Config compatibility**: no `helpers/config.py` changes. Existing env var
  names/types (including the legacy `EMBEDING_MODEL_ID` and `VECTR_DB_PATH`
  spellings) are locked by
  `test_settings_keep_langchain_migration_env_vars_compatible`.
- **Characterization tests added** (pinning pre-migration behaviour that later
  phases intentionally change):
  - chunking: splitter ignores `overlap_size`, chunks carry `metadata={}`
    (`test_process_file_content_characterization_overlap_and_metadata`)
  - prompt assembly: exact full prompt and system history
    (`test_answer_rag_question_exact_prompt_characterization`)
  - process-and-push: `push_after_process_task` indexing glue and the
    `WORKFLOW_STARTED` chain payload (`test_push_after_process_task_*`,
    `test_process_workflow_starts_chain_*` in `src/tests/test_tasks.py`)

## Phase 1 — Documents: loaders and splitter

Replace `ProcessController`'s custom document handling with LangChain's.

- [x] Delete the local `Document` dataclass; use
      `langchain_core.documents.Document` everywhere (`page_content`, `metadata`)
- [x] `get_file_loader`: build real loaders from stored bytes — write bytes to
      a temp file (or use byte loaders) and use `TextLoader` / `PyMuPDFLoader`
      by extension, replacing the commented-out implementation
- [x] `process_file_content`: use `RecursiveCharacterTextSplitter` with the
      request's `chunk_size` and `overlap_size` (the current splitter ignores overlap)
- [x] Propagate metadata per chunk: `source`, `project_id`, `asset_id`/`file_id`,
      and `chunkd_order` — today splitter chunks get `metadata={}`
- [x] Update `tasks/file_processing.py` chunk-record creation to consume LC
      `Document`s (`.page_content`, `.metadata`) with no schema changes
- [x] Tests: loader selection by extension, splitter honours size/overlap,
      metadata preserved end-to-end into `DataChunk` records
- [x] Remove now-unused imports (`TextLoader`/`PyMuPDFLoader` dead code path,
      custom splitter) once the LC path is proven
- [x] (Clean Architecture) Start the layering with this slice: create
      `src/domain/` (chunk metadata/splitting concepts as framework-free
      types: no FastAPI, SQLAlchemy, or vendor imports) and
      `src/application/` (document use-case service orchestrating
      load → split); LangChain loaders/splitter live in infrastructure
      adapters behind application ports, and `ProcessController` delegates
      to the application service (kept as a facade until Phase 7)

Exit criteria: `process_project_file` produces equivalent (now overlapping,
metadata-carrying) chunks; controller/task tests updated and green.

## Phase 2 — Embeddings and chat models via LangChain

Replace `LLMInterface` + hand-written providers.

- [x] Add `langchain-openai` (`OpenAIEmbeddings`, `ChatOpenAI`) and
      `langchain-cohere` (`CohereEmbeddings`, `ChatCohere`) wiring behind
      `LLMProviderFactory`, driven by the existing settings
      (model ids, `DEFAULT_GENERATION_TEMPERATURE`,
      `DEFAULT_GENERATION_MAX_OUTPUT_TOKENS`, `DEFAULT_INPUT_MAX_CHARACTERS`)
- [x] Introduce a transitional shim if needed: keep an internal interface
      exposing `chat_model` (a `BaseChatModel`) and `embeddings`
      (an `Embeddings` instance, async `aembed_documents`/`aembed_query`)
      so `NLPController` and tasks can be migrated one call site at a time
- [x] Replace `construct_prompt` dict-building with LC message types
      (`SystemMessage`/`HumanMessage`/`ChatPromptTemplate` values)
- [x] Fix by construction: no mutation of caller's history list, no sync SDK
      calls on the event loop (use `ainvoke`/`aembed_*`)
- [x] Preserve Cohere query/document `input_type` distinction via the LC
      embeddings API; preserve OpenAI `base_url` support
- [ ] Unknown provider now raises (match `VectorDBProviderFactory` behaviour)
      instead of factory returning `None`
- [ ] Tests: factory returns LC types per backend; fake embeddings/chat models
      drive controller tests; truncation of over-long inputs still applied
- [x] (Clean Architecture) Define application ports for chat/embeddings
      (`Protocol`s in `src/application/ports/` with application-owned DTOs
      for messages/requests/results — no LangChain/vendor types in port
      signatures); infrastructure LLM adapters implement the ports and map
      LC/SDK types inside the adapter only
- [ ] (Clean Architecture) Unify the composition root: one factory imported
      only by `main.py`/`celery_app.py` that builds concrete adapters and
      injects them (plus `Settings`) into application services via
      constructors — replacing the duplicated wiring in `startup_span` /
      `get_setup_utils` and `BaseController`'s global `get_settings()` for
      migrated services; routes receive services via FastAPI `Depends`
      providers reading `app.state` registrations

Exit criteria: generation and embedding call sites use LC objects; old
`generate_text`/`embed_text`/`construct_prompt` surface removed or reduced to
a thin shim with no remaining callers.

## Phase 3 — Vector stores as LangChain VectorStores

Expose Qdrant and PGVector through the `VectorStore` + retriever interfaces.

- [ ] Qdrant: adopt `langchain-qdrant` (`QdrantVectorStore`) or implement a
      `VectorStore` adapter over the existing client, preserving:
      collection naming `collection_{embedding_size}_{project_id}`, point ids
      = chunk ids, payload `{"text": ..., "metadata": {...}}` (extend metadata
      with `chunk_id`, `project_id`, `asset_id` from Phase 1)
- [ ] PGVector: adopt `langchain-postgres` `PGVector` or a custom adapter,
      preserving per-project table naming and the `chunk_id` foreign key
- [ ] Provide `as_retriever()` usage (with `k=limit`) for search; map hits back
      to the existing `RetrievedDocument` shape (`text`, `score`) for routes
- [ ] Keep `VectorDBInterface` providers as the storage engine underneath the
      adapters during transition; `connect/disconnect`, `create_collection`
      (incl. `do_reset`), `delete_collection`, and collection-info routes keep
      working
- [ ] `index_into_vector_db`: switch to `aadd_documents`/`aadd_texts` with ids,
      and make failures visible (today it always returns `True` and swallows
      the insert result)
- [ ] Tests: fake/in-memory vector store tests for the controller; adapter
      unit tests for id/payload mapping; keep existing provider tests green
- [ ] (Clean Architecture) Introduce persistence ports and domain entities:
      `Protocol` repositories for Project/Asset/Chunk in
      `src/application/repositories/`, persistence-ignorant domain entities
      in `src/domain/entities/`, and SQLAlchemy implementations (today's
      `models/*Model` classes, sessionmaker injected like a `DbContext`)
      under infrastructure with ORM↔domain mapping inside the repositories —
      application services stop receiving ORM objects
- [ ] (Clean Architecture) Put the vector-store port at application level
      (index/search DTOs in application types); the Qdrant official store
      and the custom PGVector adapter are infrastructure implementations of
      that port, and `VectorDBInterface` becomes infrastructure-internal

Exit criteria: indexing and search run on `VectorStore` APIs for at least one
backend with the other behind the same interface; re-index smoke test passes
against a real Qdrant (and PGVector if used) via docker services.

## Phase 4 — RAG chain (LCEL) for search and answer

- [ ] Convert locale templates to `ChatPromptTemplate`s: keep
      `stores/llm/templates/locales/{en,ar}/rag.py` strings and the locale
      fallback behaviour of `TemplateParser`, swap `string.Template.substitute`
      for LC template formatting
- [ ] Build the answer chain as a Runnable: retriever → numbered context
      assembly (same `document_prompt` format) → prompt → chat model →
      `StrOutputParser`
- [ ] `answer_rag_question`: keep the return contract
      `(answer, full_prompt, chat_history)` for `routes/nlp.py` during
      transition, sourcing `full_prompt` from the composed prompt value
- [ ] Empty-retrieval behaviour unchanged: return `None` answer without
      calling the LLM
- [ ] `search_vector_db_collection`: delegate to the retriever; return
      `RetrievedDocument`s with scores as today
- [ ] Tests: deterministic fake retriever + fake chat model assert the exact
      composed prompt (system + documents + footer) and the empty-context path
- [ ] (Clean Architecture) Slim the presentation layer: route handlers only
      map HTTP DTOs (`routes/schemes/`) ↔ application DTOs and invoke
      application services obtained via `Depends`; remove direct model/task
      imports from routes (e.g. `routes/nlp.py` importing `ProjectModel`,
      `ChunkModel`, `index_data_content`) so endpoints go through the
      indexing/RAG application services like the workers do

Exit criteria: `ask` and `search` endpoints behave identically from the
client's perspective, powered by a composable chain instead of manual string
assembly in the controller.

## Phase 5 — LangGraph ingestion workflow

Replace the Celery chain + paging loop with an explicit graph.

- [ ] Define graph state (`TypedDict`): `project_id`, `file_id`, `chunk_size`,
      `overlap_size`, `do_reset`, plus accumulators (`asset_ids`,
      `inserted_chunks`, `processed_files`) and error/signal fields mirroring
      today's `ResponseSignal` payloads
- [ ] Nodes: `load_project` → `fetch_assets` → `download_and_load`
      (MinIO + Phase 1 loaders) → `split` → `persist_chunks` →
      `reset_collection` (conditional on `do_reset`) → `embed_and_index`
      (paged, replacing `data_indexing`'s while-loop) → `finish`
- [ ] Conditional edges for today's failure branches: no asset for `file_id`,
      no files in project, indexing insertion failure → failure state with the
      same signals as the current tasks
- [ ] Wire execution: `process_workflow` Celery task becomes a thin entry
      point that `ainvoke`s the compiled graph and translates graph state to
      the current return payload (`signal`, ids, counts); keep
      `update_state` progress reporting from inside nodes if still needed
- [ ] Idempotency: re-running the graph with `do_reset=1` must reproduce the
      current reset semantics (delete collection + chunks) exactly once
- [ ] Explicitly defer/skip the checkpointer unless resumable runs are
      required; note the decision in this file
- [ ] Tests: graph unit tests with fake nodes/deps per branch (success,
      missing asset, no files, insert failure); task tests updated from
      `_process_project_file`/`_index_data_content` internals to graph level
- [ ] (Clean Architecture) Place the graph in `src/application/workflows/`:
      nodes depend only on application services, ports, and domain DTOs (no
      FastAPI/Celery/SQLAlchemy imports in the graph module); Celery tasks
      become thin background entry points (like an ASP.NET worker host) that
      obtain the compiled graph from the composition root, invoke it, and
      translate state to task payloads/`update_state`

Exit criteria: `/process-and-push/{project_id}` end-to-end behaviour matches
the Celery chain it replaces; no more `push_after_process_task` glue.

## Phase 6 — LangGraph query workflow (optional / stretch)

Only if Phase 4's chain needs branching logic.

- [ ] `StateGraph` for ask: `retrieve` → conditional edge (no hits → done with
      `None` answer) → `generate` → `finish`
- [ ] Add a branch only for a concrete need (e.g. query rewriting/retry on low
      scores, citation assembly); otherwise keep Phase 4's LCEL chain
- [ ] Reuse the Phase 4 prompt templates and retriever inside nodes
- [ ] (Clean Architecture) Same placement rule as Phase 5: the query graph
      lives in `src/application/workflows/` and `routes/nlp.py` handlers
      only invoke it through the injected application service
- [ ] Tests per branch with fakes, as in Phase 5

Exit criteria: query path is a graph only where branching earns its keep.

## Phase 7 — Cleanup and documentation

- [ ] Delete superseded code: custom `LLMInterface`/provider internals,
      custom `Document`/splitter leftovers, `VectorDBInterface` if fully
      replaced, dead commented loader code, stale `singal` keys touched along
      the way
- [ ] Prune `requirements.txt`: drop direct `openai`/`cohere`/`qdrant-client`
      only if nothing imports them directly anymore (check first — LC provider
      packages may still need them as peers)
- [ ] Update `README.md`: architecture/flow for loaders → splitter →
      embeddings → vector store → retriever → chain/graph, and any changed
      env vars (aim: none)
- [ ] Confirm docker stack (Postgres/pgvector, Qdrant, MinIO, Redis/RabbitMQ,
      workers) needs no service changes; update worker commands only if task
      entry points moved
- [ ] No Alembic migration expected; if payload/metadata changes require one,
      add it in this phase with a downgrade path
- [ ] (Clean Architecture) Complete the folder restructure into layers,
      incrementally introduced in Phases 1–5: `src/domain/` (entities, value
      objects, domain rules — no framework imports), `src/application/`
      (services/use cases, workflows, ports, repository interfaces, DTOs),
      `src/infrastructure/` (persistence ORM + repository implementations,
      LLM/vector/storage/template adapters, composition-root factory), and
      `src/presentation/` (FastAPI routes + schemas, Celery task entry
      points). Move `controllers/` → `application/services/`,
      `models/db_schemes/` + `*Model` repositories →
      `infrastructure/persistence/`, `stores/` → `infrastructure/`
      (llm/vectordb/storage/templates), `routes/` → `presentation/api/`,
      `tasks/` → `presentation/workers/`; `main.py` and `celery_app.py`
      remain the only composition roots at `src/` level. Update all imports,
      tests, and docker entrypoints accordingly
- [ ] (Clean Architecture) Finish domain-entity adoption: no ORM objects
      cross the application boundary (repositories map ORM ↔ domain
      entities), ports carry application DTOs only, and the Phase 1–2
      facades/shims (`ProcessController`, transitional LLM shim) are deleted

Exit criteria: codebase has one way to do each job; no LC-unaware duplicates
of loaders, embeddings, chat, or vector search remain.

## Phase 8 — Verification and rollout

- [ ] Full unit suite green (`pytest -q`), with `test_routes`, `test_tasks`,
      `test_controllers`, `test_nlp_controller`, `test_factories`,
      `test_llm_providers`, `test_vector_providers` updated to the new seams
      (fakes at LC interfaces, not at removed custom interfaces)
- [ ] Integration pass against docker services: upload → process →
      process-and-push → index info → search → ask, for both backends the
      deployment supports (Qdrant at minimum)
- [ ] Re-index existing projects (chunk overlap and metadata changed in
      Phase 1; payload ids in Phase 3) and sanity-check retrieval quality
- [ ] Compare before/after on a sample corpus: chunk counts, inserted counts,
      answer prompts (capture `full_prompt` from `/ask` responses)
- [ ] (Clean Architecture) Verify layering with automated architecture
      tests (import-linter config or AST-based test): `domain` imports only
      stdlib/domain; `application` imports `domain` + ports/DTOs only (no
      FastAPI, Celery, SQLAlchemy, or vendor SDKs); `infrastructure` does
      not import `presentation`; concrete provider/client construction
      happens only in the composition roots/factories (grep-guarded)
- [ ] Rollback plan: each phase is a separate PR off `lang-change`;
      reverting a phase restores the previous adapter path — do not merge
      `lang-change` to `main` until Phases 1–5 and 7–8 checklists are complete

---

## Open decisions (resolve in Phase 0)

Resolved in Phase 0 — see "Phase 0 decisions" above for rationale.

- [x] Official LC vector-store packages vs. adapters over existing providers,
      per backend (Qdrant / PGVector) — **Qdrant: official
      `langchain-qdrant`; PGVector: custom adapter over the existing provider**
- [x] LangGraph checkpointer: none, in-memory, or Postgres-backed —
      **none initially (deferred)**
- [x] Keep Celery permanently as the outer executor (recommended) vs. replace
      task dispatch with LangGraph-run workers — **Celery stays outer
      executor; one task `ainvoke`s the graph**
- [x] Whether `/ask` grows citations/metadata in its response (API change) or
      stays byte-compatible — **stays byte-compatible**
