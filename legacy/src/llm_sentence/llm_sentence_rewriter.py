"""
LLMSentenceRewriter
===================
Takes a list of ASL glosses (e.g. ["I", "WANT", "WATER"]) and rewrites
them into a natural English sentence using an LLM, with optional
Traditional Chinese translation.

Design constraints (per project spec):
- Must NOT add key information not present in the gloss list.
- Only minimal necessary grammar adjustments.
- Original meaning must be preserved.
- Chinese translation is optional (enabled by flag).

Backend options (checked in order):
  1. OpenAI-compatible API  – set OPENAI_API_KEY (and optionally
                               OPENAI_API_BASE / OPENAI_MODEL).
  2. Ollama local server    – if OPENAI_API_KEY is absent and
                               `ollama` is reachable on localhost:11434,
                               model is taken from OLLAMA_MODEL env var
                               (default: "llama3").
  3. Fallback / offline     – rule-based title-case join, no translation.

Environment variables
---------------------
  OPENAI_API_KEY  – enables OpenAI / compatible API
  OPENAI_API_BASE – override base URL (default: https://api.openai.com/v1)
  OPENAI_MODEL    – model name (default: gpt-3.5-turbo)
  OLLAMA_MODEL    – Ollama model name (default: llama3)
  LLM_TRANSLATE   – set to "1" to always include Chinese translation
"""

from __future__ import annotations

import json
import os
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class RewriteResult:
    gloss_list: list[str]
    raw_gloss_string: str
    english_sentence: str
    chinese_translation: str | None  # None when not requested / unavailable
    backend_used: str  # "openai" | "ollama" | "fallback"


# ------------------------------------------------------------------ #
# Prompt builder                                                       #
# ------------------------------------------------------------------ #

_SYSTEM_PROMPT = textwrap.dedent("""\
You are an ASL (American Sign Language) gloss-to-English sentence converter.

Rules you MUST follow:
1. Only use the exact words given in the gloss list – do NOT invent new
   content or add information that is not in the glosses.
2. Apply the minimum grammar changes required to make the result sound
   like natural spoken English (add articles, conjugate verbs, adjust
   word order if needed).
3. Keep the original meaning intact.
4. Output valid JSON with exactly these fields:
   {
     "english": "<natural English sentence>",
     "chinese": "<Traditional Chinese translation, or empty string if not requested>"
   }
   Do NOT add any other text outside the JSON object.
""")


def _build_user_prompt(glosses: list[str], include_chinese: bool) -> str:
    gloss_str = " ".join(glosses)
    lines = [
        f"Gloss list: {gloss_str}",
        "",
        f"Convert the above to a natural English sentence.{'  Also provide a Traditional Chinese translation.' if include_chinese else '  Leave the chinese field as an empty string.'}",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# HTTP helper (no external dependency)                                #
# ------------------------------------------------------------------ #

def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 15) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ------------------------------------------------------------------ #
# Backends                                                             #
# ------------------------------------------------------------------ #

def _call_openai(system: str, user: str) -> tuple[str, str]:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
    model = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
        "max_tokens": 256,
    }
    resp = _post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    text = resp["choices"][0]["message"]["content"].strip()
    return text, "openai"


def _call_ollama(system: str, user: str) -> tuple[str, str]:
    model = os.environ.get("OLLAMA_MODEL", "llama3")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    resp = _post_json("http://localhost:11434/api/chat", payload)
    text = resp["message"]["content"].strip()
    return text, "ollama"


# ------------------------------------------------------------------ #
# JSON parse helper                                                    #
# ------------------------------------------------------------------ #

def _parse_llm_output(raw: str) -> tuple[str, str]:
    """
    Try to parse the LLM JSON response.
    Returns (english, chinese).  Falls back gracefully if parsing fails.
    """
    # Strip markdown code fences if present
    stripped = raw.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        obj = json.loads(stripped)
        english = str(obj.get("english", "")).strip()
        chinese = str(obj.get("chinese", "")).strip()
        return english, chinese
    except (json.JSONDecodeError, KeyError):
        # LLM didn't return valid JSON – just use whatever it said
        return stripped, ""


# ------------------------------------------------------------------ #
# Fallback rule-based rewriter (no LLM)                               #
# ------------------------------------------------------------------ #

def _fallback_rewrite(glosses: list[str]) -> tuple[str, str]:
    """
    Minimal offline fallback: title-case join + period.
    No Chinese translation.
    """
    words = [g.capitalize() for g in glosses]
    sentence = " ".join(words) + "."
    # Simple pronoun fix: "I" should always be capitalised
    sentence = sentence.replace(" i ", " I ").replace(" i.", " I.")
    if sentence.startswith("i "):
        sentence = "I " + sentence[2:]
    return sentence, ""


# ------------------------------------------------------------------ #
# Public API                                                           #
# ------------------------------------------------------------------ #

class LLMSentenceRewriter:
    """
    Parameters
    ----------
    include_chinese : bool
        Whether to request a Traditional Chinese translation.
        Can be toggled at runtime via ``self.include_chinese``.
    timeout_sec : int
        HTTP timeout for LLM API calls.
    """

    def __init__(self, include_chinese: bool = True, timeout_sec: int = 15) -> None:
        self.include_chinese = include_chinese
        self.timeout_sec = timeout_sec

    def rewrite(self, glosses: list[str]) -> RewriteResult:
        """
        Main entry point.  Returns a RewriteResult even if the LLM is
        unavailable (falls back to rule-based rewriter).
        """
        if not glosses:
            return RewriteResult(
                gloss_list=[],
                raw_gloss_string="",
                english_sentence="",
                chinese_translation=None,
                backend_used="none",
            )

        raw_gloss_string = " ".join(glosses)
        user_prompt = _build_user_prompt(glosses, self.include_chinese)

        english, chinese, backend = self._call_llm(user_prompt, glosses)

        if not english:
            english, chinese = _fallback_rewrite(glosses)
            backend = "fallback"

        return RewriteResult(
            gloss_list=list(glosses),
            raw_gloss_string=raw_gloss_string,
            english_sentence=english,
            chinese_translation=chinese if self.include_chinese and chinese else None,
            backend_used=backend,
        )

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    def _call_llm(self, user_prompt: str, glosses: list[str]) -> tuple[str, str, str]:
        """
        Returns (english, chinese, backend_name).
        Tries OpenAI → Ollama → fallback.
        """
        # --- OpenAI / compatible API ---
        if os.environ.get("OPENAI_API_KEY"):
            try:
                raw, backend = _call_openai(_SYSTEM_PROMPT, user_prompt)
                english, chinese = _parse_llm_output(raw)
                return english, chinese, backend
            except Exception as exc:  # noqa: BLE001
                print(f"[LLMSentenceRewriter] OpenAI call failed: {exc}")

        # --- Ollama ---
        try:
            raw, backend = _call_ollama(_SYSTEM_PROMPT, user_prompt)
            english, chinese = _parse_llm_output(raw)
            if english:
                return english, chinese, backend
        except Exception as exc:  # noqa: BLE001
            print(f"[LLMSentenceRewriter] Ollama call failed: {exc}")

        # --- Fallback ---
        english, chinese = _fallback_rewrite(glosses)
        return english, chinese, "fallback"
