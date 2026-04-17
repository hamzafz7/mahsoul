from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI key. Expected env var: OPENAI_API_KEY
    openai_api_key: str | None = None

    rag_collection: str = "agri_knowledge"
    rag_persist_dir: str = "./data/chroma"
    rag_sources: str = (
        r"./data/grape.json;"
        r"./data/tomato.json;"
        r"./data/potato.json"
    )

    open_meteo_timeout_s: float = 10.0
    soilgrids_timeout_s: float = 12.0


settings = Settings()
