"""LangChain-backed LLM providers (infrastructure layer).

Phase 2 task 1: `ChatOpenAI`/`OpenAIEmbeddings` and
`ChatCohere`/`CohereEmbeddings` are wired behind `LLMProviderFactory`.
The providers expose the LangChain objects as `.chat_model` / `.embeddings`
and keep the previous provider surface (`set_generation_model`,
`set_embedding_model`, `generate_text`, `embed_text`, `construct_prompt`,
`.enums`, `.embedding_size`) as a transitional compatibility shim so
existing callers keep working until the Phase 2 shim task migrates them
to the LangChain objects directly.
"""

import logging

from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from stores.llm.LLMEnums import CoHereEnums, DocumentTypeEnum, OpenAIEnums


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


def _to_lc_messages(chat_history) -> list[BaseMessage]:
    messages: list[BaseMessage] = []
    for item in chat_history or []:
        if isinstance(item, BaseMessage):
            messages.append(item)
        elif isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "system":
                messages.append(SystemMessage(content=str(content)))
            elif role == "assistant":
                messages.append(AIMessage(content=str(content)))
            else:
                messages.append(HumanMessage(content=str(content)))
        else:
            messages.append(HumanMessage(content=str(item)))
    return messages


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

    def _embed_texts(self, texts, document_type):
        raise NotImplementedError

    async def _aembed_texts(self, texts, document_type):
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

    # -- transitional compatibility surface --------------------------------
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

    def construct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": self.process_text(prompt)}

    def generate_text(
        self,
        prompt: str,
        chat_history: list = None,
        max_output_tokens: int = None,
        temperature: float = None,
    ):
        if self.chat_model is None:
            self.logger.error("Generation model was not set")
            return None

        bind_kwargs = self._bind_kwargs(max_output_tokens, temperature)
        model = self.chat_model.bind(**bind_kwargs) if bind_kwargs else self.chat_model

        # Never mutate the caller's history list (the old providers did).
        messages = _to_lc_messages(chat_history)
        messages.append(
            HumanMessage(content=self.process_text(prompt))
        )
        response = model.invoke(messages)
        return _content_to_text(response.content)

    async def agenerate_messages(
        self,
        messages: list,
        max_output_tokens: int = None,
        temperature: float = None,
    ):
        """Async generation from LC messages (no sync SDK call on the loop)."""
        if self.chat_model is None:
            self.logger.error("Generation model was not set")
            return None

        bind_kwargs = self._bind_kwargs(max_output_tokens, temperature)
        model = self.chat_model.bind(**bind_kwargs) if bind_kwargs else self.chat_model
        response = await model.ainvoke(messages)
        return _content_to_text(response.content)

    def embed_text(self, text, document_type: str = None):
        if self.embeddings is None:
            self.logger.error("Embedding model was not set")
            return None
        texts = [text] if isinstance(text, str) else list(text)
        return self._embed_texts(texts, document_type)

    async def aembed_text(self, text, document_type: str = None):
        if self.embeddings is None:
            self.logger.error("Embedding model was not set")
            return None
        texts = [text] if isinstance(text, str) else list(text)
        return await self._aembed_texts(texts, document_type)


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

    def _embed_texts(self, texts, document_type):
        # The previous OpenAI provider embedded texts untruncated.
        return self.embeddings.embed_documents(texts)

    async def _aembed_texts(self, texts, document_type):
        return await self.embeddings.aembed_documents(texts)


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
        # is bound per call in generate_text (see base class).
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

    def _embed_texts(self, texts, document_type):
        # The previous Cohere provider truncated texts and distinguished
        # query vs document input types.
        truncated = [self.process_text(text) for text in texts]
        if document_type == DocumentTypeEnum.QUERY.value:
            return [self.embeddings.embed_query(text) for text in truncated]
        return self.embeddings.embed_documents(truncated)

    async def _aembed_texts(self, texts, document_type):
        # LC CohereEmbeddings maps aembed_query -> search_query and
        # aembed_documents -> search_document input types.
        truncated = [self.process_text(text) for text in texts]
        if document_type == DocumentTypeEnum.QUERY.value:
            return [
                await self.embeddings.aembed_query(text) for text in truncated
            ]
        return await self.embeddings.aembed_documents(truncated)
