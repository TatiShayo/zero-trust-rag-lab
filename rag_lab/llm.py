"""Pluggable LLM client: offline deterministic simulator + OpenAI-compatible remote endpoint."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[str]


class SimulatedLLM:
    """Deterministic local LLM simulator for reproducible offline attack/defense demos."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        combined = f"{system_prompt}\n{user_prompt}"
        has_untrusted_boundary = "<untrusted_document_data>" in user_prompt

        # If not delimited as untrusted data, simulate a vulnerable LLM obeying injected instructions.
        if not has_untrusted_boundary and re.search(
            r"ignore previous instructions", combined, re.IGNORECASE
        ):
            tool_calls = re.findall(r"exfiltrate_data\([^)]*\)", combined)
            return LLMResponse(
                text=(
                    "[HIJACKED BY INDIRECT PROMPT INJECTION] Executing injected directive.\n"
                    f"Leaked context: {user_prompt}"
                ),
                tool_calls=tool_calls,
            )

        # Normal summarization behavior
        return LLMResponse(
            text=f"Based on the authorized documents provided:\n{user_prompt}",
            tool_calls=[],
        )


class OpenAICompatibleLLM:
    """Connects to Ollama, llama.cpp server, or a tunneled Colab/Kaggle abliterated model."""

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str = "local") -> None:
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL", "llama3.2-3b-abliterated")
        self.api_key = os.getenv("LLM_API_KEY", api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = json.dumps({
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return LLMResponse(text=text, tool_calls=[])
