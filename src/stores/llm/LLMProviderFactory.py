from .LLMEnums import LLMEnums

# Phase 2 task 1: LangChain-backed providers (infrastructure layer),
# exposed under the previous provider names for a compatible surface.
from infrastructure.llm_providers import (
    LangChainCohereProvider as CoHereProvider,
    LangChainOpenAIProvider as OpenAIProvider,
)
class LLMProviderFactory:
    def __init__(self,config:dict):
        self.config=config
    
    def create(self, provider:str):
        if provider == LLMEnums.OPENAI.value:
            return OpenAIProvider(
                api_key=self.config.OPENAI_API_KEY,
                base_url=self.config.OPENAI_API_URL,
                default_generation_max_output_tokens=self.config.DEFAULT_GENERATION_MAX_OUTPUT_TOKENS,
                default_generation_temperature=self.config.DEFAULT_GENERATION_TEMPERATURE,
                default_input_max_characters=self.config.DEFAULT_INPUT_MAX_CHARACTERS
            )

        if provider == LLMEnums.COHERE.value:
            return CoHereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_generation_max_output_tokens=self.config.DEFAULT_GENERATION_MAX_OUTPUT_TOKENS,
                default_generation_temperature=self.config.DEFAULT_GENERATION_TEMPERATURE,
                default_input_max_characters=self.config.DEFAULT_INPUT_MAX_CHARACTERS
            )


        raise ValueError(
            f"Unsupported LLM provider {provider!r}; "
            f"expected one of {[e.value for e in LLMEnums]}"
        )


