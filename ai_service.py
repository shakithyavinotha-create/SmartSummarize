
"""
AI Service — Google Gemini Integration
IndicLearn AI
"""

import os
import json
import logging
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

logger = logging.getLogger(__name__)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"

HISTORY_WINDOW = 20

_client = None


def _get_client():
    global _client

    if not GEMINI_API_KEY:
        return None

    if _client is None:
        # Correct Gemini API client initialization
        _client = genai.Client(api_key=GEMINI_API_KEY)

    return _client


# Shared helpers

def _strip_code_fences(text: str) -> str:
    text = (text or "").strip()

    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) > 1 else text

        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]

    return text.strip()


def _empty_translation(word, language, note=""):
    return {
        "native": "",
        "pronunciation": "",
        "meaning": note or f"Translation unavailable for '{word}' right now.",
        "example_sentence": "",
        "sentence_translation": "",
        "usage": "",
        "usage_explanation": "",
        "word": word,
        "error": True,
    }


class AIServiceError(Exception):

    def __init__(self, reason, message):
        self.reason = reason
        self.message = message
        super().__init__(message)


FRIENDLY_MESSAGES = {
    "invalid_key": "API key is invalid. Please check the server's Gemini API key configuration.",
    "rate_limit": "Rate limit exceeded. Please wait and try again.",
    "timeout": "That request timed out. Please try again.",
    "network": "Internet connection problem. Please check your connection.",
    "server_error": "AI service is temporarily unavailable. Please try again shortly.",
    "safety_blocked": "I can't help with that particular request.",
    "empty": "I didn't get a response that time. Please try again.",
    "truncated": "The response got cut off. Please try again.",
    "unknown": "Something went wrong. Please try again.",
}


def _classify_error(exc: Exception) -> AIServiceError:

    msg = str(exc).lower()

    if any(k in msg for k in (
        "api_key_invalid", "api key not valid", "401",
        "permission_denied", "unauthenticated"
    )):
        return AIServiceError("invalid_key", FRIENDLY_MESSAGES["invalid_key"])

    if any(k in msg for k in (
        "resource_exhausted", "429", "quota", "rate limit"
    )):
        return AIServiceError("rate_limit", FRIENDLY_MESSAGES["rate_limit"])

    if any(k in msg for k in ("timeout", "timed out", "deadline")):
        return AIServiceError("timeout", FRIENDLY_MESSAGES["timeout"])

    if any(k in msg for k in (
        "connection", "network", "dns", "unreachable", "resolve"
    )):
        return AIServiceError("network", FRIENDLY_MESSAGES["network"])

    if any(k in msg for k in ("unavailable", "503", "internal", "500")):
        return AIServiceError("server_error", FRIENDLY_MESSAGES["server_error"])

    if any(k in msg for k in ("safety", "blocked", "recitation")):
        return AIServiceError("safety_blocked", FRIENDLY_MESSAGES["safety_blocked"])

    logger.exception("Unknown Gemini error: %s", exc)

    return AIServiceError("unknown", FRIENDLY_MESSAGES["unknown"])


def _extract_text_safely(response) -> str:

    text = getattr(response, "text", None)

    if text:
        return text

    candidates = getattr(response, "candidates", None) or []

    if not candidates:
        raise AIServiceError("empty", FRIENDLY_MESSAGES["empty"])

    candidate = candidates[0]

    finish_reason = str(
        getattr(candidate, "finish_reason", "")
    ).upper()

    if "SAFETY" in finish_reason:
        raise AIServiceError(
            "safety_blocked",
            FRIENDLY_MESSAGES["safety_blocked"]
        )

    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) if content else None

    if not parts:
        raise AIServiceError("empty", FRIENDLY_MESSAGES["empty"])

    collected = "".join(
        getattr(p, "text", "")
        for p in parts
        if getattr(p, "text", None)
    )

    if not collected:
        raise AIServiceError("empty", FRIENDLY_MESSAGES["empty"])

    if "MAX_TOKENS" in finish_reason:
        logger.warning("Gemini response reached MAX_TOKENS.")

    return collected


def _call_gemini(
    contents,
    system_instruction=None,
    max_tokens=800,
    json_mode=False,
    temperature=0.7,
    retry=True
):

    client = _get_client()

    if not client:
        raise AIServiceError(
            "invalid_key",
            "GEMINI_API_KEY is missing from the .env file."
        )

    config_kwargs = {
        "max_output_tokens": max_tokens,
        "temperature": temperature
    }

    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    config = types.GenerateContentConfig(**config_kwargs)

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=config
        )

    except Exception as exc:

        classified = _classify_error(exc)

        if retry and classified.reason in (
            "timeout", "network", "server_error"
        ):
            logger.warning(
                "Gemini error [%s]. Retrying once.",
                classified.reason
            )

            time.sleep(0.6)

            return _call_gemini(
                contents,
                system_instruction,
                max_tokens,
                json_mode,
                temperature,
                retry=False
            )

        raise classified

    return _extract_text_safely(response)


# Word translation

def get_word_translation(word, language):

    prompt = f"""
You are an expert {language} language teacher.

Translate this English word or short phrase into {language}:
"{word}"

Reply ONLY with one valid JSON object.
Do not include markdown or extra text.

{{
  "native": "translation in native script",
  "pronunciation": "romanized pronunciation",
  "meaning": "brief meaning",
  "example_sentence": "example in native script",
  "sentence_translation": "English translation",
  "usage": "short usage explanation"
}}
"""

    def _attempt(max_tokens):

        raw = _call_gemini(
            prompt,
            max_tokens=max_tokens,
            json_mode=True,
            temperature=0.4
        )

        cleaned = _strip_code_fences(raw)

        parsed = json.loads(cleaned)

        if not isinstance(parsed, dict):
            raise ValueError("Response was not a JSON object")

        return parsed

    parsed = None

    try:

        parsed = _attempt(max_tokens=1024)

    except AIServiceError as e:

        logger.warning(
            "Translation AI error [%s]: %s",
            e.reason,
            e.message
        )

        return _empty_translation(word, language, note=e.message)

    except (json.JSONDecodeError, TypeError, ValueError) as e:

        logger.warning(
            "Gemini JSON parse failed: %s. Retrying.",
            e
        )

        try:

            parsed = _attempt(max_tokens=2048)

        except AIServiceError as e2:

            logger.warning(
                "Translation retry error [%s]: %s",
                e2.reason,
                e2.message
            )

            return _empty_translation(word, language, note=e2.message)

        except (json.JSONDecodeError, TypeError, ValueError) as e2:

            logger.warning("Gemini JSON parse failed again: %s", e2)

            return _empty_translation(
                word,
                language,
                note="Could not parse the AI response. Please try again."
            )

    def _field(key):

        val = parsed.get(key)

        return val.strip() if isinstance(val, str) else ""

    usage = _field("usage")

    return {
        "native": _field("native"),
        "pronunciation": _field("pronunciation"),
        "meaning": _field("meaning"),
        "example_sentence": _field("example_sentence"),
        "sentence_translation": _field("sentence_translation"),
        "usage": usage,
        "usage_explanation": usage,
        "word": word,
    }


# Chat tutor

def _build_system_instruction(language):

    return f"""
You are Mayur, the friendly AI assistant built into IndicLearn AI.

The user's selected language is {language}.

You are a helpful general-purpose assistant.

You can help with:
- Language learning
- Translation
- Grammar
- Pronunciation
- Programming
- Mathematics
- Science
- History
- Technology
- General questions

Understand English, Tamil written in English letters,
and other Indian language transliterations.

When teaching {language}, provide:
- Native script
- Pronunciation
- Meaning
- Example sentence
- English translation
- Usage explanation

Keep responses friendly, educational and concise.
"""


def chat_with_tutor(message, language, history=None):

    if not GEMINI_API_KEY:

        return (
            f"Namaste! I'm Mayur. Ask me anything about {language}. "
            "Please configure the Gemini API key on the server."
        )

    system_instruction = _build_system_instruction(language)

    contents = []

    for h in (history or [])[-HISTORY_WINDOW:]:

        role = "model" if h.get("role") == "assistant" else "user"

        text = h.get("content", "")

        if text:
            contents.append({
                "role": role,
                "parts": [{"text": text}]
            })

    contents.append({
        "role": "user",
        "parts": [{"text": message}]
    })

    try:

        reply = _call_gemini(
            contents,
            system_instruction=system_instruction,
            max_tokens=1200,
            json_mode=False,
            temperature=0.8
        )

    except AIServiceError as e:

        logger.warning(
            "Chat AI error [%s]: %s",
            e.reason,
            e.message
        )

        return FRIENDLY_MESSAGES.get(
            e.reason,
            FRIENDLY_MESSAGES["unknown"]
        )

    return reply.strip()
