"""Simple checker for a local LLM chat endpoint (e.g., Ollama)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("test_local_llm")


@dataclass(slots=True)
class TestResult:
    ok: bool
    latency_s: float
    response_text: str
    raw: dict[str, Any] | None = None


def call_local_llm(endpoint: str, model: str, prompt: str, timeout: float) -> TestResult:
    """Send a single chat message to a local LLM endpoint."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    start = time.time()
    try:
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        latency = time.time() - start
        resp.raise_for_status()
        data = resp.json()
        content = (
            data.get("message", {}).get("content")
            or data.get("response")
            or data.get("content")
            or ""
        )
        return TestResult(ok=True, latency_s=latency, response_text=content, raw=data)
    except Exception as exc:  # pragma: no cover - network failures
        latency = time.time() - start
        logger.exception("Local LLM call failed")
        return TestResult(ok=False, latency_s=latency, response_text=str(exc), raw=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test a local LLM chat endpoint.")
    parser.add_argument(
        "--endpoint",
        default="http://localhost:11434/api/chat",
        help="Chat endpoint URL (default: http://localhost:11434/api/chat)",
    )
    parser.add_argument(
        "--model",
        default="qwen3:30b-a3b-thinking-2507-q4_K_M",
        help="Model name to use (e.g., qwen3:30b-a3b-thinking-2507-q4_K_M)",
    )
    parser.add_argument(
        "--prompt",
        default="Hello! Please reply briefly.",
        help="Prompt to send to the model.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Request timeout in seconds (default: 120).",
    )
    args = parser.parse_args()

    result = call_local_llm(args.endpoint, args.model, args.prompt, args.timeout)
    status = "OK" if result.ok else "FAILED"
    summary = {
        "status": status,
        "latency_s": round(result.latency_s, 3),
        "response_text": result.response_text,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
