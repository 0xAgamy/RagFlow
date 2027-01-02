"""LangChain-backed LLM providers (infrastructure layer).

Implements the application `ChatPort` / `EmbeddingsPort` protocols with
`ChatOpenAI`/`OpenAIEmbeddings` and `ChatCohere`/`CohereEmbeddings`.
LangChain and vendor types are mapped inside this adapter only; the
application layer sees application DTOs (see `application.dtos`).

Model selection stays explicit via `set_generation_model` /
`set_embedding_model`, called by the composition root at startup.
"""

import logging
from typing import Sequence

from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from application.dtos import ChatMessageDTO
from stores.llm.LLMEnums import CoHereEnums, OpenAIEnums


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(getattr(item, "text", item)))
        return "".join(parts)
    return str(content)


def _role_to_message(role: str, content: str) -> BaseMessage:
    if role == "system":
        return SystemMessage(content=content)
    if role == "assistant":
        return AIMessage(content=content)
    return HumanMessage(content=content)


class _LangChainProviderBase:
    enums = None

    def __init__(
        self,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):
        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature
        self.generation_model_id = None
        self.embedding_model_id = None
        self.embedding_size = None
        self.chat_model = None
        self.embeddings = None
        self.logger = logging.getLogger(__name__)

    # -- hooks implemented by each vendor provider -------------------------
    def _build_chat_model(self):
        raise NotImplementedError

    def _build_embeddings(self):
        raise NotImplementedError

    async def _aembed_documents(self, texts):
        raise NotImplementedError

    async def _aembed_query(self, text):
        raise NotImplementedError

    def _bind_kwargs(self, max_output_tokens, temperature):
        max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self.default_generation_max_output_tokens
        )
        bind_kwargs = {}
        if temperature is not None:
            bind_kwargs["temperature"] = temperature
        if max_output_tokens is not None:
            bind_kwargs["max_tokens"] = max_output_tokens
        return bind_kwargs

    # -- model selection (called by the composition root) ------------------
    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id
        self.chat_model = self._build_chat_model()

    def set_embedding_model(self, model_id: str, embedding_size):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size
        self.embeddings = self._build_embeddings()

    def process_text(self, text: str):
        if self.default_input_max_characters:
            text = text[: self.default_input_max_characters]
        return text.strip()

    # -- EmbeddingsPort ------------------------------------------------------
    async def embed_documents(self, texts: Sequence[str]):
        if self.embeddings is None:
            self.logger.error("Embedding model was not set")
            return None
        return await self._aembed_documents(list(texts))

    async def embed_query(self, text: str):
        if self.embeddings is None:
            self.logger.error("Embedding model was not set")
            return None
        return await self._aembed_query(text)

    # -- ChatPort ------------------------------------------------------------
    async def agenerate(
        self,
        messages: Sequence[ChatMessageDTO],
        *,
        max_output_tokens: int = None,
        temperature: float = None,
    ):
        if self.chat_model is None:
            self.logger.error("Generation model was not set")
            return None

        bind_kwargs = self._bind_kwargs(max_output_tokens, temperature)
        model = self.chat_model.bind(**bind_kwargs) if bind_kwargs else self.chat_model
        lc_messages = [
            _role_to_message(
                message.role,
                self.process_text(str(message.content)),
            )
            for message in messages
        ]
        response = await model.ainvoke(lc_messages)
        return _content_to_text(response.content)


class LangChainOpenAIProvider(_LangChainProviderBase):
    enums = OpenAIEnums

    def __init__(
        self,
        api_key: str,
        base_url: str = None,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):
        super().__init__(
            default_input_max_characters=default_input_max_characters,
            default_generation_max_output_tokens=default_generation_max_output_tokens,
            default_generation_temperature=default_generation_temperature,
        )
        self.api_key = api_key
        self.base_url = base_url

    def _build_chat_model(self):
        return ChatOpenAI(
            model=self.generation_model_id,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.default_generation_temperature,
            max_tokens=self.default_generation_max_output_tokens,
        )

    def _build_embeddings(self):
        return OpenAIEmbeddings(
            model=self.embedding_model_id,
            api_key=self.api_key,
            base_url=self.base_url,
        )

    async def _aembed_documents(self, texts):
        # The previous OpenAI provider embedded texts untruncated.
        return await self.embeddings.aembed_documents(texts)

    async def _aembed_query(self, text):
        return (await self.embeddings.aembed_documents([text]))[0]


class LangChainCohereProvider(_LangChainProviderBase):
    enums = CoHereEnums

    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):
        super().__init__(
            default_input_max_characters=default_input_max_characters,
            default_generation_max_output_tokens=default_generation_max_output_tokens,
            default_generation_temperature=default_generation_temperature,
        )
        self.api_key = api_key

    def _build_chat_model(self):
        # ChatCohere has no max_tokens constructor field; max_output_tokens
        # is bound per call in agenerate (see base class).
        return ChatCohere(
            model=self.generation_model_id,
            cohere_api_key=self.api_key,
            temperature=self.default_generation_temperature,
        )

    def _build_embeddings(self):
        return CohereEmbeddings(
            model=self.embedding_model_id,
            cohere_api_key=self.api_key,
        )

    async def _aembed_documents(self, texts):
        # LC CohereEmbeddings maps aembed_documents -> search_document.
        truncated = [self.process_text(text) for text in texts]
        return await self.embeddings.aembed_documents(truncated)

    async def _aembed_query(self, text):
        # LC CohereEmbeddings maps aembed_query -> search_query.
        return await self.embeddings.aembed_query(self.process_text(text))
