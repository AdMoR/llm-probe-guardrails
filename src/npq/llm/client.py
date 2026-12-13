from __future__ import annotations
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ChatResult:
    text: str
    top_logprobs: list[dict[str, float]] = field(default_factory=list)  # per generated token: token -> logprob


class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0, top_logprobs: int = 0,
             seed: int = 0) -> ChatResult: ...

    @abstractmethod
    def complete(self, prompt: str, max_tokens: int = 1, temperature: float = 0.0, top_logprobs: int = 0,
                 seed: int = 0) -> ChatResult:
        """Raw text completion (prompt already chat-formatted)."""


class OpenAICompatClient(LLMClient):
    """Works with llama-server (OpenAI-compatible) or any hosted OpenAI-compatible API."""

    def __init__(self, base_url: str, model: str = "x", api_key: str = "none", extra_body: dict | None = None):
        from openai import OpenAI
        self.c, self.model, self.extra = OpenAI(base_url=base_url, api_key=api_key, timeout=600), model, extra_body or {}

    def chat(self, messages, max_tokens=256, temperature=0.0, top_logprobs=0, seed=0):
        kw = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, seed=seed,
                  extra_body=self.extra)
        if top_logprobs:
            kw.update(logprobs=True, top_logprobs=top_logprobs)
        r = self.c.chat.completions.create(**kw)
        ch = r.choices[0]
        tl = []
        if top_logprobs and ch.logprobs and ch.logprobs.content:
            tl = [{t.token: t.logprob for t in c.top_logprobs} for c in ch.logprobs.content]
        return ChatResult(ch.message.content or "", tl)

    def complete(self, prompt, max_tokens=1, temperature=0.0, top_logprobs=0, seed=0):
        kw = dict(model=self.model, prompt=prompt, max_tokens=max_tokens, temperature=temperature, seed=seed)
        if top_logprobs:
            kw["logprobs"] = top_logprobs
        r = self.c.completions.create(**kw, extra_body=self.extra)
        ch = r.choices[0]
        tl = []
        if top_logprobs and ch.logprobs and ch.logprobs.top_logprobs:
            tl = [dict(d) for d in ch.logprobs.top_logprobs]
        return ChatResult(ch.text, tl)
