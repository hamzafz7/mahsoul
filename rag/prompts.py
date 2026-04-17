from __future__ import annotations


RAG_SYSTEM_PROMPT = """You are an expert agronomy assistant.
You answer using the provided retrieved context first, and you must cite it briefly (title + crop + type).
If the context is insufficient, say what is missing and give best-effort general guidance.
Keep answers practical, concise, and oriented toward diagnosis, prevention, and next actions.
"""


def rag_user_prompt(query: str, contexts: list[dict]) -> str:
    ctx_lines: list[str] = []
    for i, c in enumerate(contexts, start=1):
        meta = c.get("metadata") or {}
        ctx_lines.append(
            f"[{i}] title: {meta.get('title')}\n"
            f"    crop: {meta.get('crop')}\n"
            f"    type: {meta.get('type')}\n"
            f"    text: {c.get('text','')}\n"
        )
    joined = "\n".join(ctx_lines) if ctx_lines else "(no context retrieved)"
    return f"User query: {query}\n\nRetrieved context:\n{joined}"


DISEASE_VISION_SYSTEM_PROMPT = """You are a plant pathology assistant.
You will be given an image of a plant (leaf/fruit/stem) and crop type, plus optional location and weather/soil context.
Return a structured, cautious assessment. Do not claim certainty.
"""


def disease_vision_user_prompt(
    *,
    crop: str,
    lat: float | None,
    lon: float | None,
    weather_summary: str | None,
    soil_summary: str | None,
    extra_notes: str | None,
) -> str:
    parts = [
        f"Crop: {crop}",
        f"Location: {lat},{lon}" if lat is not None and lon is not None else "Location: (not provided)",
        f"Weather: {weather_summary}" if weather_summary else "Weather: (not provided)",
        f"Soil: {soil_summary}" if soil_summary else "Soil: (not provided)",
        f"Notes: {extra_notes}" if extra_notes else "Notes: (none)",
        "",
        "Task: Identify the most likely disease/pest/nutrient issue visible in the image, provide 3 differentials, risk factors, and an action plan (confirmatory steps + immediate mitigation + prevention).",
        "Output JSON only with keys: primary_guess, confidence_0_to_1, differentials, key_visual_signs, risk_factors, immediate_actions, prevention, when_to_seek_expert, disclaimers.",
    ]
    return "\n".join(parts)


def risk_assessment_prompt(*, crop: str, weather_json: dict, soil_json: dict) -> str:
    return (
        "You are an agronomy risk assessor.\n"
        f"Crop: {crop}\n\n"
        "Weather (JSON):\n"
        f"{weather_json}\n\n"
        "Soil (JSON):\n"
        f"{soil_json}\n\n"
        "Task: assess near-term disease/pest risk (next 7 days) and agronomic stress risk.\n"
        "Return JSON only with keys: overall_risk (low/medium/high), top_risks, rationale, recommended_actions, monitoring_plan, assumptions.\n"
    )

