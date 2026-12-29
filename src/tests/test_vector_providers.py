from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from stores.vectordb.providers.PgVectorProvider import PgVectorProvider
from stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider


def run(awaitable):
    return asyncio.run(awaitable)


class FakeQdrantClient:
    def __init__(self, exists_values=None):
        self.exists_values = iter(exists_values or [])
        self.deleted: list[str] = []
        self.created: list[dict] = []
        self.uploads: list[dict] = []
        self.query_result = None

    def collection_exists(self, collection_name):
        try:
            return next(self.exists_values)
        except StopIteration:
            return True

    def delete_collection(self, collection_name):
        self.deleted.append(collection_name)
        return True

    def create_collection(self, **kwargs):
        self.created.append(kwargs)
        return True

    def upload_collection(self, **kwargs):
        self.uploads.append(kwargs)
        return True

    def upsert(self, collection_name, points, wait):
        self.uploads.append(
            {
                "collection_name": collection_name,
                "points": points,
                "ids": [point.id for point in points],
                "payload": [point.payload for point in points],
                "wait": wait,
            }
        )
        return True

    def query_points(self, **kwargs):
        return self.query_result


def make_provider(client: FakeQdrantClient) -> QdrantDBProvider:
    provider = QdrantDBProvider(
        db_client="http://qdrant.test",
        default_vector_size=384,
        distance_method="COSINE",
    )
    provider.client = client
    return provider


def test_qdrant_delete_collection_only_deletes_when_collection_exists():
    client = FakeQdrantClient(exists_values=[False])
    provider = make_provider(client)

    result = run(provider.delete_collection("collection_384_1"))

    assert result is None
    assert client.deleted == []


def test_qdrant_create_collection_resets_and_creates_missing_collection():
    client = FakeQdrantClient(exists_values=[True, False])
    provider = make_provider(client)

    result = run(
        provider.create_collection(
            collection_name="collection_384_1",
            embedding_size=384,
            do_reset=True,
        )
    )

    assert result is True
    assert client.deleted == ["collection_384_1"]
    assert client.created[0]["collection_name"] == "collection_384_1"
    assert client.created[0]["vectors_config"].size == 384


def test_qdrant_create_collection_returns_false_for_existing_collection():
    client = FakeQdrantClient(exists_values=[True])
    provider = make_provider(client)

    result = run(
        provider.create_collection(
            collection_name="collection_384_1",
            embedding_size=384,
        )
    )

    assert result is False
    assert client.created == []


def test_qdrant_insert_many_batches_payloads_and_waits():
    client = FakeQdrantClient()
    provider = make_provider(client)

    result = run(
        provider.insert_many(
            collection_name="collection_384_1",
            texts=["a", "b", "c"],
            vectors=[[1], [2], [3]],
            metadata=[{"page": 1}, {"page": 2}, {"page": 3}],
            record_id=[101, 102, 103],
            batch_size=2,
        )
    )

    assert result is True
    assert len(client.uploads) == 2
    assert client.uploads[0]["ids"] == [101, 102]
    assert client.uploads[1]["ids"] == [103]
    assert client.uploads[0]["payload"][0] == {
        "text": "a",
        "metadata": {"page": 1},
    }
    assert all(upload["wait"] is True for upload in client.uploads)


def test_qdrant_insert_many_defaults_record_ids_and_metadata():
    client = FakeQdrantClient()
    provider = make_provider(client)

    result = run(
        provider.insert_many(
            collection_name="collection_384_1",
            texts=["a", "b"],
            vectors=[[1], [2]],
        )
    )

    assert result is True
    assert client.uploads[0]["ids"] == [0, 1]
    assert client.uploads[0]["payload"] == [
        {"text": "a", "metadata": {}},
        {"text": "b", "metadata": {}},
    ]


def test_qdrant_insert_many_returns_false_for_mismatched_payloads():
    client = FakeQdrantClient()
    provider = make_provider(client)

    result = run(
        provider.insert_many(
            collection_name="collection_384_1",
            texts=["a", "b"],
            vectors=[[1]],
            record_id=[101, 102],
        )
    )

    assert result is False
    assert client.uploads == []


def test_qdrant_insert_many_returns_false_for_short_metadata():
    client = FakeQdrantClient()
    provider = make_provider(client)

    result = run(
        provider.insert_many(
            collection_name="collection_384_1",
            texts=["a", "b"],
            vectors=[[1], [2]],
            metadata=[{"page": 1}],
            record_id=[101, 102],
        )
    )

    assert result is False
    assert client.uploads == []


def test_qdrant_insert_one_without_record_id_returns_false():
    client = FakeQdrantClient()
    provider = make_provider(client)

    result = run(
        provider.insert_one(
            collection_name="collection_384_1",
            text="text",
            vector=[1.0],
        )
    )

    assert result is False
    assert client.uploads == []


def test_vector_providers_reject_unknown_distance_method():
    with pytest.raises(ValueError, match="Unsupported distance method"):
        QdrantDBProvider(
            db_client="http://qdrant.test",
            default_vector_size=384,
            distance_method="EUCLID",
        )
    with pytest.raises(ValueError, match="Unsupported distance method"):
        PgVectorProvider(
            db_client=object(),
            default_vector_size=384,
            distance_method="EUCLID",
        )


class FakePgVectorSession:
    def __init__(self):
        self.statements = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False

    def begin(self):
        session = self

        class BeginContext:
            async def __aenter__(self):
                return session

            async def __aexit__(self, exc_type, exc_value, traceback):
                return False

        return BeginContext()

    async def execute(self, statement, params=None):
        self.statements.append((str(statement), params))
        return SimpleNamespace(
            scalars=lambda: SimpleNamespace(all=lambda: ["pgvector_384_1"])
        )


def test_pgvector_list_all_collections_builds_single_statement():
    session = FakePgVectorSession()
    provider = PgVectorProvider(
        db_client=lambda: session,
        default_vector_size=384,
        distance_method="COSINE",
    )

    result = run(provider.list_all_collections())

    assert result == ["pgvector_384_1"]
    statement, params = session.statements[0]
    assert "WHERE schemaname = current_schema()" in statement
    assert params == {"prefix": "pgvector"}



def test_qdrant_search_returns_retrieved_documents():
    client = FakeQdrantClient()
    client.query_result = SimpleNamespace(
        points=[
            SimpleNamespace(score=0.9, payload={"text": "first"}),
            SimpleNamespace(score=0.7, payload={"text": "second"}),
        ]
    )
    provider = make_provider(client)

    result = run(
        provider.search_by_vector(
            collection_name="collection_384_1",
            vector=[0.1, 0.2],
            limit=2,
        )
    )

    assert [(document.text, document.score) for document in result] == [
        ("first", 0.9),
        ("second", 0.7),
    ]


def test_qdrant_insert_one_rejects_missing_collection():
    client = FakeQdrantClient(exists_values=[False])
    provider = make_provider(client)

    result = run(
        provider.insert_one(
            collection_name="missing",
            text="text",
            vector=[1.0],
        )
    )

    assert result is False
    assert client.uploads == []
