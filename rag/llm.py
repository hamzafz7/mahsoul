from __future__ import annotations

import base64

from openai import OpenAI

from .settings import settings


def get_client() -> OpenAI:
    # If api_key is None, OpenAI will read OPENAI_API_KEY from env.
    return OpenAI(api_key=settings.openai_api_key)


def chat_json(*, system: str, user: str, model: str = "gpt-4.1-mini") -> str:
    """
    Returns raw text. Callers can json.loads if needed.
    """
    client = get_client()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def chat_with_image_json(
    *,
    system: str,
    user_text: str,
    image_b64: str,
    model: str = "gpt-4.1-mini",
) -> str:
    client = get_client()
    # OpenAI expects a data URL for inline images.
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            },
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""
