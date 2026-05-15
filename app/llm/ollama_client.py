import os
import json
import requests
from typing import Dict, Any, Optional

from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class OllamaError(Exception):
    pass


def ollama_generate(
    prompt: str,
    system: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 2048,
    response_format: Optional[str] = None,
) -> str:
    """
    Calls local Ollama generation API.
    """
    payload: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    if system:
        payload["system"] = system

    if response_format:
        payload["format"] = response_format

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=120,
        )
    except requests.RequestException as e:
        raise OllamaError(f"Could not connect to Ollama: {str(e)}")

    if response.status_code != 200:
        raise OllamaError(
            f"Ollama returned {response.status_code}: {response.text}"
        )

    data = response.json()
    return data.get("response", "").strip()


def ollama_json_generate(
    prompt: str,
    system: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> Dict[str, Any]:
    """
    Calls Ollama and tries to parse JSON from the response.
    Useful for structured extraction.
    """
    text = ollama_generate(
        prompt=prompt,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format="json",
    )

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to recover JSON if model wrapped it in text/code block.
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1 and end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        raise OllamaError(f"LLM did not return valid JSON. Raw response:\n{text}")


def check_ollama_health() -> Dict[str, Any]:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        if response.status_code != 200:
            return {
                "ok": False,
                "status_code": response.status_code,
                "error": response.text,
            }

        data = response.json()
        models = [m.get("name") for m in data.get("models", [])]

        return {
            "ok": True,
            "base_url": OLLAMA_BASE_URL,
            "configured_model": OLLAMA_MODEL,
            "available_models": models,
            "configured_model_available": OLLAMA_MODEL in models,
        }

    except Exception as e:
        return {
            "ok": False,
            "base_url": OLLAMA_BASE_URL,
            "error": str(e),
        }
