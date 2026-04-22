from __future__ import annotations

import json


SYSTEM_PROMPT = """
You are a strict ASL demo post-processor.
You only post-process token sequences from a vision model.
You must never invent tokens outside the allowed vocabulary.
If constrained templates are provided, choose only from those templates.
If confidence is insufficient, keep uncertainty explicit in uncertain_segments.
You may produce a natural-language sentence for display, and this sentence may include function words
(such as prepositions, auxiliaries, particles), but final_tokens must stay constrained.
Always write natural_text in English.
Return JSON only.
""".strip()


def build_user_prompt(payload: dict) -> str:
    return (
        "Re-rank the ASL sentence prediction using the structured input below.\n"
        "Rules:\n"
        "- Keep tokens inside allowed_demo_vocab.\n"
        "- If expected_templates exists, final_tokens must match one of them.\n"
        "- If the input is already strong, do not rewrite aggressively.\n"
        "- If any segment is uncertain, include it in uncertain_segments with 2-3 options.\n"
        "- final_text should be strict token text (space-joined from final_tokens).\n"
        "- natural_text must be user-facing English and may add function words for grammar.\n"
        "- Keep natural_text semantically faithful to final_tokens.\n"
        "- Output JSON with keys: final_text, final_tokens, natural_text, confidence_level, uncertain_segments, notes.\n\n"
        f"INPUT_JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
