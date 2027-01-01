"""Phase 2 task 1: LangChain providers behind LLMProviderFactory (no network)."""

import asyncio
from types import SimpleNamespace

from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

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


class FakeChatModel:
    def __init__(self):
        self.bound_kwargs = {}
        self.calls = []

    def bind(self, **kwargs):
        self.bound_kwargs = kwargs
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="generated")


class FakeCohereEmbeddings:
    def __init__(self):
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(texts)
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text):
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


def test_generate_text_uses_langchain_messages_without_mutating_history():
    provider = LangChainOpenAIProvider(
        api_key="sk-test",
        default_generation_max_output_tokens=256,
        default_generation_temperature=0.2,
    )
    fake_chat = FakeChatModel()
    provider.chat_model = fake_chat
    history = [{"role": "system", "content": "SYS"}]

    result = provider.generate_text(
        prompt="hello",
        chat_history=history,
        max_output_tokens=42,
        temperature=0.3,
    )

    assert result == "generated"
    assert history == [{"role": "system", "content": "SYS"}]
    messages = fake_chat.calls[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "hello"
    assert fake_chat.bound_kwargs == {"temperature": 0.3, "max_tokens": 42}

    unset = LangChainOpenAIProvider(api_key="sk-test")
    assert unset.generate_text(prompt="hello") is None


def test_cohere_embed_text_distinguishes_query_and_document_input_types():
    provider = LangChainCohereProvider(api_key="test", default_input_max_characters=5)
    fake_embeddings = FakeCohereEmbeddings()
    provider.embeddings = fake_embeddings

    assert provider.embed_text("question", document_type="query") == [[0.3, 0.4]]
    assert fake_embeddings.query_calls == ["quest"]  # truncated to 5 chars

    assert provider.embed_text(["document"], document_type="document") == [[0.1, 0.2]]
    assert fake_embeddings.document_calls == [["docum"]]


class FakeAsyncChatModel:
    def __init__(self):
        self.bound_kwargs = {}
        self.calls = []

    def bind(self, **kwargs):
        self.bound_kwargs = kwargs
        return self

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="async generated")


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


def run(awaitable):
    return asyncio.run(awaitable)


def test_agenerate_messages_uses_ainvoke_and_binds_generation_params():
    provider = LangChainCohereProvider(
        api_key="test", default_generation_max_output_tokens=99
    )
    fake_chat = FakeAsyncChatModel()
    provider.chat_model = fake_chat
    messages = [SystemMessage(content="SYS"), HumanMessage(content="hello")]

    result = run(provider.agenerate_messages(messages, temperature=0.3))

    assert result == "async generated"
    assert fake_chat.calls == [messages]
    assert fake_chat.bound_kwargs == {"temperature": 0.3, "max_tokens": 99}


def test_cohere_aembed_text_preserves_input_type_distinction():
    provider = LangChainCohereProvider(api_key="test", default_input_max_characters=5)
    fake_embeddings = FakeAsyncCohereEmbeddings()
    provider.embeddings = fake_embeddings

    assert run(provider.aembed_text("question", document_type="query")) == [[0.3, 0.4]]
    assert fake_embeddings.query_calls == ["quest"]

    assert run(provider.aembed_text(["document"], document_type="document")) == [
        [0.1, 0.2]
    ]
    assert fake_embeddings.document_calls == [["docum"]]


def test_openai_aembed_text_uses_aembed_documents():
    class FakeAsyncOpenAIEmbeddings:
        def __init__(self):
            self.document_calls = []

        async def aembed_documents(self, texts):
            self.document_calls.append(texts)
            return [[0.5] for _ in texts]

    provider = LangChainOpenAIProvider(api_key="sk-test")
    fake_embeddings = FakeAsyncOpenAIEmbeddings()
    provider.embeddings = fake_embeddings

    assert run(provider.aembed_text(["a long document text"])) == [[0.5]]
    assert fake_embeddings.document_calls == [["a long document text"]]
