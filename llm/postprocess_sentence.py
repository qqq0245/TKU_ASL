from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from llm.ollama_client import OllamaClient
from llm.prompt_templates import SYSTEM_PROMPT, build_user_prompt

TOKEN_NOUN = {
    "STUDENT": "student",
    "MOTHER": "mother",
    "FATHER": "father",
    "TEACHER": "teacher",
    "FRIEND": "friend",
    "FAMILY": "family",
    "YOU": "you",
    "BOOK": "book",
    "SCHOOL": "school",
    "WATER": "water",
    "HOME": "home",
}

TOKEN_VERB_ING = {
    "GO": "going",
    "STUDY": "studying",
    "DRINK": "drinking",
    "EAT": "eating",
    "WORK": "working",
    "LEARN": "learning",
    "WANT": "wanting",
    "GIVE": "giving",
    "HELP": "helping",
}

TEMPLATE_NATURAL_EN = {
    "STUDENT GO SCHOOL": "The student is going to school.",
    "STUDENT STUDY BOOK": "The student is studying from a book.",
    "MOTHER DRINK WATER": "The mother is drinking water.",
}


def load_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    return json.loads(text)


def _capitalize_sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return text[0].upper() + text[1:]


def fallback_natural_text(final_tokens: list[str]) -> str:
    key = " ".join(final_tokens).strip().upper()
    if key in TEMPLATE_NATURAL_EN:
        return TEMPLATE_NATURAL_EN[key]
    tokens = [token.upper() for token in final_tokens if token.strip()]
    if not tokens:
        return ""

    if len(tokens) == 1:
        word = TOKEN_NOUN.get(tokens[0], tokens[0].lower())
        return _capitalize_sentence(f"{word}.")

    subject = tokens[0]
    verb = tokens[1] if len(tokens) > 1 else ""
    obj = tokens[2] if len(tokens) > 2 else ""
    subject_text = "you" if subject == "YOU" else f"the {TOKEN_NOUN.get(subject, subject.lower())}"
    if verb in TOKEN_VERB_ING:
        verb_text = TOKEN_VERB_ING[verb]
        if obj:
            obj_text = TOKEN_NOUN.get(obj, obj.lower())
            if verb == "GO" and obj == "SCHOOL":
                return _capitalize_sentence(f"{subject_text} is {verb_text} to {obj_text}.")
            if verb == "STUDY" and obj == "BOOK":
                return _capitalize_sentence(f"{subject_text} is {verb_text} from a {obj_text}.")
            article = "" if obj in {"WATER", "HOME", "SCHOOL"} else "a "
            return _capitalize_sentence(f"{subject_text} is {verb_text} {article}{obj_text}.")
        return _capitalize_sentence(f"{subject_text} is {verb_text}.")

    # Fallback: keep meaning faithful with minimal grammar completion.
    words = [TOKEN_NOUN.get(token, token.lower()) for token in tokens]
    return _capitalize_sentence(" ".join(words) + ".")


def generate_natural_text_variants(final_tokens: list[str]) -> list[str]:
    tokens = [token.upper() for token in final_tokens if token.strip()]
    if not tokens:
        return []

    variants: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        text = text.strip()
        if not text:
            return
        if text not in seen:
            seen.add(text)
            variants.append(text)

    key = " ".join(tokens).strip().upper()
    template_variants = {
        "STUDENT GO SCHOOL": [
            "The student is going to school.",
            "The student goes to school.",
            "Is the student going to school?",
            "Does the student go to school?",
        ],
        "STUDENT STUDY BOOK": [
            "The student is studying from a book.",
            "The student is studying with a book.",
            "The student studies from a book.",
            "Is the student studying from a book?",
        ],
        "MOTHER DRINK WATER": [
            "The mother is drinking water.",
            "The mother drinks water.",
            "Is the mother drinking water?",
            "Does the mother drink water?",
        ],
    }
    known_template_variants = template_variants.get(key, [])
    for text in known_template_variants:
        add(text)

    subject = tokens[0]
    verb = tokens[1] if len(tokens) > 1 else ""
    obj = tokens[2] if len(tokens) > 2 else ""
    subject_text = "you" if subject == "YOU" else f"the {TOKEN_NOUN.get(subject, subject.lower())}"
    subject_question = "you" if subject == "YOU" else subject_text
    obj_text = TOKEN_NOUN.get(obj, obj.lower()) if obj else ""
    article = "" if obj in {"WATER", "HOME", "SCHOOL"} else "a "

    if len(tokens) == 1:
        add(fallback_natural_text(tokens))
        add(_capitalize_sentence(f"Is it {TOKEN_NOUN.get(subject, subject.lower())}?"))
        return variants

    # For non-curated sequences, stay conservative. Showing one faithful
    # deterministic rendering is safer than inventing awkward grammar.
    if not known_template_variants:
        add(fallback_natural_text(tokens))
        return variants

    if verb == "GO":
        destination = f"to {obj_text}" if obj_text else ""
        add(_capitalize_sentence(f"{subject_text} is going {destination}."))
        add(_capitalize_sentence(f"{subject_text} goes {destination}."))
        add(_capitalize_sentence(f"Is {subject_question} going {destination}?"))
        add(_capitalize_sentence(f"Does {subject_question} go {destination}?"))
    elif verb == "STUDY":
        if obj_text:
            add(_capitalize_sentence(f"{subject_text} is studying from {article}{obj_text}."))
            add(_capitalize_sentence(f"{subject_text} is studying with {article}{obj_text}."))
            add(_capitalize_sentence(f"{subject_text} studies from {article}{obj_text}."))
            add(_capitalize_sentence(f"Is {subject_question} studying from {article}{obj_text}?"))
        else:
            add(_capitalize_sentence(f"{subject_text} is studying."))
            add(_capitalize_sentence(f"Is {subject_question} studying?"))
    elif verb == "DRINK":
        if obj_text:
            add(_capitalize_sentence(f"{subject_text} is drinking {article}{obj_text}."))
            add(_capitalize_sentence(f"{subject_text} drinks {article}{obj_text}."))
            add(_capitalize_sentence(f"Is {subject_question} drinking {article}{obj_text}?"))
            add(_capitalize_sentence(f"Does {subject_question} drink {article}{obj_text}?"))
        else:
            add(_capitalize_sentence(f"{subject_text} is drinking."))
    else:
        add(fallback_natural_text(tokens))
        if obj_text:
            add(_capitalize_sentence(f"Is {subject_question} {TOKEN_VERB_ING.get(verb, verb.lower())} {article}{obj_text}?"))

    add(fallback_natural_text(tokens))
    return variants


class SentencePostProcessor:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.config = load_json(self.project_root / "configs" / "final29_llm_config.json")
        self.client = OllamaClient(
            base_url=str(self.config.get("base_url", "http://127.0.0.1:11434")),
            timeout_sec=int(self.config.get("timeout_sec", 60)),
        )

    def _normalize_response(self, raw_text: str) -> dict[str, Any]:
        text = raw_text.strip()
        if text.startswith("```"):
            lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
            text = "\n".join(lines).strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LLM response is not valid JSON: {exc}") from exc
        final_tokens = [str(token) for token in payload.get("final_tokens", [])]
        strict_text = str(payload.get("final_text", "")).strip()
        natural_text = str(payload.get("natural_text", "")).strip()
        if not strict_text and final_tokens:
            strict_text = " ".join(final_tokens)
        if not natural_text:
            natural_text = fallback_natural_text(final_tokens)
        else:
            # Enforce English output policy; fall back to deterministic English rendering.
            has_ascii_words = bool(re.search(r"[A-Za-z]{2,}", natural_text))
            has_cjk = bool(re.search(r"[\u4e00-\u9fff]", natural_text))
            if (not has_ascii_words) or has_cjk:
                natural_text = fallback_natural_text(final_tokens)
        return {
            "final_text": strict_text,
            "final_tokens": final_tokens,
            "natural_text": natural_text,
            "confidence_level": str(payload.get("confidence_level", "unknown")).strip(),
            "uncertain_segments": list(payload.get("uncertain_segments", [])),
            "notes": list(payload.get("notes", [])),
        }

    def process(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        model_name = str(self.config.get("model", "qwen2.5:1.5b"))
        fallback_model = str(self.config.get("fallback_model", "llama3.2:1b"))
        request_payload = {
            "model": model_name,
            "system_prompt": SYSTEM_PROMPT,
            "user_payload": payload,
        }
        prompt = build_user_prompt(payload)
        errors: list[str] = []
        raw_response: dict[str, Any] | None = None

        for candidate_model in [model_name, fallback_model]:
            try:
                raw_response = self.client.generate(
                    model=candidate_model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=float(self.config.get("temperature", 0.2)),
                    top_p=float(self.config.get("top_p", 0.9)),
                    max_tokens=int(self.config.get("max_tokens", 256)),
                )
                normalized = self._normalize_response(str(raw_response.get("response", "")))
                normalized["llm_model"] = candidate_model
                normalized["fallback_used"] = candidate_model != model_name
                normalized["fallback_reason"] = "primary_model_failed" if candidate_model != model_name else ""
                return request_payload, raw_response, normalized
            except Exception as exc:
                errors.append(f"{candidate_model}: {exc}")

        raise RuntimeError(" | ".join(errors))
