from __future__ import annotations

from openai import OpenAI


def get_openai_client(api_key: str | None) -> OpenAI:
    # If api_key is None, OpenAI will read OPENAI_API_KEY from env.
    return OpenAI(api_key=api_key)


def embed_texts(client: OpenAI, texts: list[str], *, model: str = "text-embedding-3-small") -> list[list[float]]:
    if not texts:
        return []
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]
