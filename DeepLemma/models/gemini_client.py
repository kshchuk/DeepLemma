"""Gemini LLM and embedding wrappers."""

from __future__ import annotations

import logging
from typing import List, Sequence

import google.generativeai as genai
import requests
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.gemini import Gemini as LlamaIndexGemini
from llama_index.core.llms.llm import (
    LLM,
    ChatMessage,
    MessageRole,
    ChatResponseGen,
    CompletionResponseGen,
)
from llama_index.core.llms.function_calling import ChatResponse

logger = logging.getLogger(__name__)


SAFETY_SETTINGS = {
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
}


class GeminiLLM:
    """Thin wrapper around Google Gemini models."""

    def __init__(self, model_name: str, api_key: str) -> None:
        self.model_name = model_name
        self.api_key = api_key
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(model_name=model_name)

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate text from Gemini with optional system prompt."""
        try:
            parts = []
            if system_prompt:
                parts.append({"role": "system", "parts": [system_prompt]})
            parts.append({"role": "user", "parts": [prompt]})
            response = self._model.generate_content(
                parts,
                safety_settings=SAFETY_SETTINGS,
            )
            return response.text or ""
        except Exception as exc:
            logger.exception("Gemini generation failed")
            raise RuntimeError("Gemini generation failed") from exc

    def as_llama_index(self) -> LlamaIndexGemini:
        """Return a LlamaIndex-compatible Gemini LLM."""
        return LlamaIndexGemini(model=self.model_name, api_key=self.api_key)


class LocalLLM(LLM):
    """LLM wrapper for a local HTTP chat endpoint (e.g., Ollama)."""

    endpoint: str
    model: str
    timeout: float = 120.0

    class Config:
        arbitrary_types_allowed = True
        extra = "allow"

    def __init__(self, endpoint: str, model: str, timeout: float = 120.0) -> None:
        super().__init__(endpoint=endpoint, model=model, timeout=timeout)

    @property
    def metadata(self):
        class _Meta:
            def __init__(self, model_name: str) -> None:
                self.model_name = model_name
                self.is_chat_model = True
                self.context_window = 8192
                self.num_output = 512
                self.model_kwargs = {}

        return _Meta(self.model)

    def _chat(self, messages: Sequence[ChatMessage], **kwargs) -> ChatResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": message.role.value, "content": message.content}
                for message in messages
            ],
            "stream": False,
        }
        try:
            resp = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            content = (
                data.get("message", {}).get("content")
                or data.get("response")
                or data.get("content")
                or ""
            )
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=content)
            )
        except Exception as exc:
            logger.exception("Local LLM request failed")
            raise RuntimeError("Local LLM request failed") from exc

    # --- Required abstract methods ---
    def chat(self, messages: Sequence[ChatMessage], **kwargs) -> ChatResponse:
        return self._chat(messages, **kwargs)

    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs
    ) -> ChatResponseGen:
        return iter([self._chat(messages, **kwargs)])

    def complete(self, prompt: str, **kwargs):
        return self.chat([ChatMessage(role=MessageRole.USER, content=prompt)], **kwargs)

    def stream_complete(self, prompt: str, **kwargs) -> CompletionResponseGen:
        return iter([self.complete(prompt, **kwargs)])

    async def achat(self, messages: Sequence[ChatMessage], **kwargs):
        raise NotImplementedError("Async chat not implemented for LocalLLM")

    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs
    ):
        raise NotImplementedError("Async stream chat not implemented for LocalLLM")

    async def acomplete(self, prompt: str, **kwargs):
        raise NotImplementedError("Async complete not implemented for LocalLLM")

    async def astream_complete(self, prompt: str, **kwargs):
        raise NotImplementedError("Async stream complete not implemented for LocalLLM")


class GeminiEmbedder:
    """Embedding wrapper around Gemini embedding model."""

    def __init__(self, embedding_model_name: str, api_key: str) -> None:
        self.embedding_model_name = embedding_model_name
        self.api_key = api_key
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(model_name=embedding_model_name)

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a list of texts and return vectors."""
        try:
            embeddings: list[list[float]] = []
            for text in texts:
                result = genai.embed_content(
                    model=self.embedding_model_name,
                    content=text,
                )
                vector = result["embedding"] if isinstance(result, dict) else result
                embeddings.append(list(vector))
            return embeddings
        except Exception as exc:
            logger.exception("Gemini embedding failed")
            raise RuntimeError("Gemini embedding failed") from exc

    def as_llama_index(self) -> GeminiEmbedding:
        """Return a LlamaIndex embedding adapter."""
        return GeminiEmbedding(model_name=self.embedding_model_name, api_key=self.api_key)


__all__ = ["GeminiLLM", "GeminiEmbedder", "LocalLLM"]
