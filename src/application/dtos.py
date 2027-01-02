"""Application-owned DTOs for the chat/embeddings ports.

No LangChain or vendor types appear here: infrastructure adapters map
these DTOs to SDK/LangChain types inside the adapter only.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChatMessageDTO:
    role: str  # "system" | "user" | "assistant"
    content: str
