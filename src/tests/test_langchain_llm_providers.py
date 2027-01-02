"""Phase 2: LangChain providers implementing application ports (no network)."""

import asyncio
from types import SimpleNamespace

from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from application.dtos import ChatMessageDTO
from infrastructure.llm_providers import (
    LangChainCohereProvider,
    LangChainOpenAIProvider,
)
from stores.llm.LLMProviderFactory import LLMProviderFactory


def llm_config():
    return SimpleNamespace(
        OPENAI_API_KEY="openai-key",
        OPENAI_API_URL="https://example.invalid/v1",
        COHERE_API_KEY="cohere-key",
        DEFAULT_GENERATION_MAX_OUTPUT_TOKENS=256,
        DEFAULT_GENERATION_TEMPERATURE=0.2,
        DEFAULT_INPUT_MAX_CHARACTERS=2048,
    )


def run(awaitable):
    return asyncio.run(awaitable)


class FakeAsyncChatModel:
    def __init__(self):
        self.bound_kwargs = {}
        self.calls = []

    def bind(self, **kwargs):
        self.bound_kwargs = kwargs
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="generated")


class FakeAsyncCohereEmbeddings:
    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    async def aembed_documents(self, texts):
        self.document_calls.append(texts)
        return [[0.1, 0.2] for _ in texts]

    async def aembed_query(self, text):
        self.query_calls.append(text)
        return [0.3, 0.4]


def test_factory_creates_langchain_openai_provider_with_settings():
    provider = LLMProviderFactory(llm_config()).create("OPENAI")

    assert isinstance(provider, LangChainOpenAIProvider)
    assert provider.chat_model is None
    assert provider.embeddings is None

    provider.set_generation_model(model_id="gpt-test")
    provider.set_embedding_model(model_id="embedding-test", embedding_size=1536)

    assert isinstance(provider.chat_model, ChatOpenAI)
    assert provider.chat_model.model_name == "gpt-test"
    assert provider.chat_model.temperature == 0.2
    assert isinstance(provider.embeddings, OpenAIEmbeddings)
    assert provider.embeddings.model == "embedding-test"
    assert provider.embedding_size == 1536


def test_factory_creates_langchain_cohere_provider_with_settings():
    provider = LLMProviderFactory(llm_config()).create("COHERE")

    assert isinstance(provider, LangChainCohereProvider)

    provider.set_generation_model(model_id="command-a-test")
    provider.set_embedding_model(model_id="embed-test", embedding_size=1024)

    assert isinstance(provider.chat_model, ChatCohere)
    assert provider.chat_model.model == "command-a-test"
    assert provider.chat_model.temperature == 0.2
    assert isinstance(provider.embeddings, CohereEmbeddings)
    assert provider.embeddings.model == "embed-test"
    assert provider.embedding_size == 1024


def test_agenerate_maps_dtos_truncates_and_binds_params():
    provider = LangChainOpenAIProvider(
        api_key="sk-test",
        default_input_max_characters=5,
        default_generation_max_output_tokens=99,
        default_generation_temperature=0.2,
    )
    fake_chat = FakeAsyncChatModel()
    provider.chat_model = fake_chat
    messages = [
        ChatMessageDTO(role="system", content="system prompt"),
        ChatMessageDTO(role="user", content="hello world"),
    ]

    result = run(
        provider.agenerate(messages, max_output_tokens=42, temperature=0.3)
    )

    assert result == "generated"
    # Caller DTOs are not mutated; truncation is applied inside the adapter.
    assert messages[1].content == "hello world"
    lc_messages = fake_chat.calls[0]
    assert isinstance(lc_messages[0], SystemMessage)
    assert isinstance(lc_messages[1], HumanMessage)
    assert [message.content for message in lc_messages] == ["syste", "hello"]
    assert fake_chat.bound_kwargs == {"temperature": 0.3, "max_tokens": 42}

    unset = LangChainOpenAIProvider(api_key="sk-test")
    assert run(unset.agenerate(messages)) is None


def test_cohere_embed_query_and_documents_preserve_input_types():
    provider = LangChainCohereProvider(api_key="test", default_input_max_characters=5)
    fake_embeddings = FakeAsyncCohereEmbeddings()
    provider.embeddings = fake_embeddings

    assert run(provider.embed_query("question")) == [0.3, 0.4]
    assert fake_embeddings.query_calls == ["quest"]  # truncated to 5 chars

    assert run(provider.embed_documents(["document"])) == [[0.1, 0.2]]
    assert fake_embeddings.document_calls == [["docum"]]


def test_openai_embed_documents_and_query_use_aembed_documents():
    class FakeAsyncOpenAIEmbeddings:
        def __init__(self):
            self.document_calls = []

        async def aembed_documents(self, texts):
            self.document_calls.append(texts)
            return [[0.5] for _ in texts]

    provider = LangChainOpenAIProvider(api_key="sk-test")
    fake_embeddings = FakeAsyncOpenAIEmbeddings()
    provider.embeddings = fake_embeddings

    assert run(provider.embed_documents(["a long document text"])) == [[0.5]]
    assert run(provider.embed_query("a long question")) == [0.5]
    assert fake_embeddings.document_calls == [
        ["a long document text"],
        ["a long question"],
    ]
