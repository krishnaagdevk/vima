"""
llm_client.py — Central multi-provider VLM router for VIMA.

Fallback chain (vision capable at every level):
  1. Anthropic Claude (ANTHROPIC_API_KEY)  — primary
  2. Nara Router / mistral-medium-3.5       (NARA_ROUTER_API_KEY) — first fallback
  3. Groq / Llama 4 Scout Vision            (GROQ_API_KEY) — second fallback
  4. Gemini 2.0 Flash                       (GEMINI_API_KEY / GOOGLE_API_KEY) — last resort

Every provider accepts:
  - system_prompt : str
  - image_blocks  : list of {"b64": <str>, "media_type": <str>}
  - text_parts    : list of str   (interleaved after images, in order)
  - max_tokens    : int

All callers should use call_vlm(); it will try providers in order, log which
provider handled the call, and raise RuntimeError only when all four fail.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# Load environment variables from .env
def load_env() -> None:
    # Try finding .env in current dir, parent dir, or absolute from __file__
    for path in [
        pathlib.Path(".env"),
        pathlib.Path("..") / ".env",
        pathlib.Path(__file__).resolve().parent.parent / ".env",
    ]:
        if path.exists():
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                val = value.strip()
                if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                    val = val[1:-1]
                os.environ[key.strip()] = val
            break

load_env()

# ── Provider constants ───────────────────────────────────────────────────────

NARA_VISION_MODEL = "mistral-medium-3-5"
NARA_CHAT_URL = "https://router.bynara.id/v1/chat/completions"

GROQ_VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

GEMINI_VISION_MODEL = os.getenv("GEMINI_CLASSIFY_MODEL", "gemini-2.0-flash")
GEMINI_URL_TMPL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "{model}:generateContent?key={key}"
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _strip_fences(raw: str) -> str:
    """Remove markdown code fences that some models wrap JSON in."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return text.strip()


# ── Provider implementations ─────────────────────────────────────────────────

def _call_anthropic(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int,
) -> str:
    """Call Anthropic Claude with vision support."""
    import anthropic as _anthropic_pkg  # lazy import — only used when key exists

    client = _anthropic_pkg.Anthropic()

    user_content: list[dict[str, Any]] = []
    for block in image_blocks:
        user_content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": block["media_type"],
                "data": block["b64"],
            },
        })
    for text in text_parts:
        user_content.append({"type": "text", "text": text})

    resp = client.messages.create(
        model=os.getenv("JUDGE_MODEL", "claude-sonnet-4-6"),
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    )
    return resp.content[0].text


def get_nara_keys() -> list[str]:
    """Retrieve NARA_ROUTER_API_KEYS if present (comma-separated), falling back to NARA_ROUTER_API_KEY."""
    raw_keys = os.getenv("NARA_ROUTER_API_KEYS")
    if raw_keys:
        keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        if keys:
            return keys
    single_key = os.getenv("NARA_ROUTER_API_KEY")
    return [single_key] if single_key else []


def _call_nara_mistral(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int,
) -> str:
    """Call Nara Router -> mistral-medium-3-5 (vision-capable) via OpenAI-compatible API with robust key rotation."""
    keys = get_nara_keys()
    if not keys:
        raise RuntimeError("NARA_ROUTER_API_KEY or NARA_ROUTER_API_KEYS not set.")

    # Build OpenAI vision format content list
    content: list[dict[str, Any]] = []
    for block in image_blocks:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{block['media_type']};base64,{block['b64']}",
            },
        })
    for text in text_parts:
        content.append({"type": "text", "text": text})

    body = {
        "model": NARA_VISION_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }

    errors = []
    for idx, api_key in enumerate(keys, 1):
        logger.debug(f"Trying Nara Router with key {idx}/{len(keys)} (prefix: {api_key[:10]})...")
        req = urllib.request.Request(
            NARA_CHAT_URL,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                payload = json.loads(resp.read())
            choices = payload.get("choices", [])
            if not choices:
                raise RuntimeError(f"Nara Router returned no choices: {payload}")
            return choices[0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            logger.warning(f"Nara Router key {idx} failed: HTTP {exc.code} - {detail}")
            errors.append(f"key {idx} ({api_key[:10]}): HTTP {exc.code} - {detail}")
        except Exception as exc:
            logger.warning(f"Nara Router key {idx} failed: {exc}")
            errors.append(f"key {idx} ({api_key[:10]}): {exc}")

    raise RuntimeError(
        "All configured Nara Router API keys failed:\n" + "\n".join(f"  {e}" for e in errors)
    )


def _call_groq(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int,
) -> str:
    """Call Groq with a vision-capable Llama model via OpenAI-compatible API."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set.")

    # Build OpenAI vision format content list
    content: list[dict[str, Any]] = []
    for block in image_blocks:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{block['media_type']};base64,{block['b64']}",
            },
        })
    for text in text_parts:
        content.append({"type": "text", "text": text})

    body = {
        "model": GROQ_VISION_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        GROQ_CHAT_URL,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq HTTP {exc.code}: {detail}") from exc

    choices = payload.get("choices", [])
    if not choices:
        raise RuntimeError(f"Groq returned no choices: {payload}")
    return choices[0]["message"]["content"].strip()


def _call_gemini(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int,
) -> str:
    """Call Gemini 2.0 Flash via REST (no google-generativeai package needed)."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not set.")

    # System prompt prepended as the first text part (Gemini has no separate system role)
    parts: list[dict[str, Any]] = [{"text": system_prompt}]
    for block in image_blocks:
        parts.append({"inline_data": {"mime_type": block["media_type"], "data": block["b64"]}})
    for text in text_parts:
        parts.append({"text": text})

    payload = json.dumps({
        "contents": [{"parts": parts}],
        "generationConfig": {"maxOutputTokens": max_tokens},
    }).encode()

    url = GEMINI_URL_TMPL.format(model=GEMINI_VISION_MODEL, key=api_key)
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini HTTP {exc.code}: {detail}") from exc

    return body["candidates"][0]["content"]["parts"][0]["text"]


# ── Public API ───────────────────────────────────────────────────────────────

def call_vlm(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int = 1000,
) -> tuple[str, str]:
    """
    Call the best available VLM with the given prompt.

    Fallback order:
      Nara Router (mistral-medium-3.5) -> Groq (meta-llama/llama-4-scout-17b-16e-instruct) -> Gemini 2.0 Flash

    Args:
      system_prompt : System / instruction prompt string.
      image_blocks  : list of {"b64": <base64 str>, "media_type": <str>}
      text_parts    : list of text strings appended after images in the user turn.
      max_tokens    : max output tokens.

    Returns:
      (raw_text, provider_name)  where provider_name is one of
      "nara_mistral", "groq", "gemini".

    Raises RuntimeError if all providers fail.
    """
    errors: list[str] = []

    # 1. Nara Router -> mistral-medium-3.5 (primary)
    if os.getenv("NARA_ROUTER_API_KEY"):
        try:
            text = _call_nara_mistral(system_prompt, image_blocks, text_parts, max_tokens)
            logger.debug("llm_client: served by nara_mistral")
            return text, "nara_mistral"
        except Exception as exc:
            logger.warning("llm_client: Nara Router failed (%s), trying Groq.", exc)
            errors.append(f"nara_mistral: {exc}")
    else:
        errors.append("nara_mistral: NARA_ROUTER_API_KEY not set")

    # 2. Groq -> Llama 4 Scout Vision (first fallback)
    if os.getenv("GROQ_API_KEY"):
        try:
            text = _call_groq(system_prompt, image_blocks, text_parts, max_tokens)
            logger.debug("llm_client: served by groq")
            return text, "groq"
        except Exception as exc:
            logger.warning("llm_client: Groq failed (%s), trying Gemini.", exc)
            errors.append(f"groq: {exc}")
    else:
        errors.append("groq: GROQ_API_KEY not set")

    # 3. Gemini (last resort)
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        try:
            text = _call_gemini(system_prompt, image_blocks, text_parts, max_tokens)
            logger.debug("llm_client: served by gemini")
            return text, "gemini"
        except Exception as exc:
            errors.append(f"gemini: {exc}")
            logger.error("llm_client: Gemini also failed (%s).", exc)
    else:
        errors.append("gemini: GEMINI_API_KEY / GOOGLE_API_KEY not set")

    raise RuntimeError(
        "All VLM providers failed. Errors:\n" + "\n".join(f"  {e}" for e in errors)
    )


def call_vlm_json(
    system_prompt: str,
    image_blocks: list[dict[str, str]],
    text_parts: list[str],
    max_tokens: int = 1000,
) -> tuple[dict, str]:
    """
    Like call_vlm but parses the response as JSON (strips markdown fences).

    Returns:
      (parsed_dict, provider_name)

    Raises json.JSONDecodeError if the model output cannot be parsed.
    """
    raw, provider = call_vlm(system_prompt, image_blocks, text_parts, max_tokens)
    return json.loads(_strip_fences(raw)), provider

