"""Thin wrapper around the OpenAI SDK (vision + structured output + tool calls)."""

from __future__ import annotations

import base64
from typing import Any, TypeVar

from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)


def image_part(image: bytes, mime: str = "image/jpeg") -> dict:
    b64 = base64.b64encode(image).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}}


def sniff_mime(image: bytes) -> str:
    if image[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


class OpenAILLM:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        from openai import OpenAI

        key = api_key or config.openai_key()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set (see .env.example)")
        self.client = OpenAI(api_key=key)
        self.model = model or config.OPENAI_MODEL

    def structured(self, system: str, text: str, schema: type[T], images: list[bytes] | None = None,
                   model: str | None = None) -> T:
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for img in images or []:
            content.append(image_part(img, sniff_mime(img)))
        resp = self.client.chat.completions.parse(
            model=model or self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            response_format=schema,
        )
        msg = resp.choices[0].message
        if msg.parsed is None:
            raise RuntimeError(f"Model refused or returned no structured output: {msg.refusal!r}")
        return msg.parsed

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        return self.client.chat.completions.create(**kwargs).choices[0].message
