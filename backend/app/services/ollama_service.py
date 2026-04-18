"""
Thin async wrapper around the Ollama /api/generate endpoint.
Falls back to a stub response when Ollama is unreachable (useful for dev/testing).
"""
import asyncio
import json
from typing import Optional

import httpx

from utils.config import settings
from utils.logger import logger

_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


class OllamaService:
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL

    # ── Public API ─────────────────────────────────────────────────────────────

    async def generate(self, prompt: str) -> str:
        """Send a prompt to Ollama and return the full text response."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 800,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                resp = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                return data.get("response", "").strip()
        except httpx.ConnectError:
            logger.warning("Ollama not reachable — returning stub response.")
            return self._stub_response(prompt)
        except Exception as exc:
            logger.error("Ollama error: %s", exc)
            raise

    async def is_healthy(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _stub_response(prompt: str) -> str:
        return (
            "⚠ LLM engine is currently offline. "
            "This is a placeholder response. "
            "Please ensure Ollama is running and the model is pulled.\n\n"
            "Command: `ollama pull mistral`"
        )


ollama_service = OllamaService()