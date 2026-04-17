from __future__ import annotations

import base64
import json
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.index import rebuild_index
from rag.llm import chat_json, chat_with_image_json
from rag.prompts import (
    DISEASE_VISION_SYSTEM_PROMPT,
    RAG_SYSTEM_PROMPT,
    disease_vision_user_prompt,
    rag_user_prompt,
    risk_assessment_prompt,
)
from rag.retrieval import retrieve
from rag.soil import fetch_soilgrids, summarize_soil
from rag.weather import fetch_open_meteo_daily, summarize_weather


app = FastAPI(title="Agri RAG API", version="1.0.0")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2)
    k: int = Field(5, ge=1, le=15)
    model: str = Field("gpt-4.1-mini")


class QueryResponse(BaseModel):
    answer: str
    contexts: list[dict[str, Any]]


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/index/rebuild")
def index_rebuild() -> dict:
    try:
        stats = rebuild_index()
        return {"ok": True, "stats": stats.__dict__}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    try:
        hits = retrieve(req.query, k=req.k)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed. Did you build the index? /index/rebuild. Error: {e}",
        )

    contexts = [{"id": h.id, "text": h.text, "metadata": h.metadata, "score": h.score} for h in hits]
    user = rag_user_prompt(req.query, contexts)
    answer = chat_json(system=RAG_SYSTEM_PROMPT, user=user, model=req.model)
    return QueryResponse(answer=answer, contexts=contexts)


class RiskRequest(BaseModel):
    crop: str = Field(..., min_length=2)
    lat: float
    lon: float
    model: str = Field("gpt-4.1-mini")


@app.post("/risk")
async def risk(req: RiskRequest) -> dict:
    try:
        weather_json = await fetch_open_meteo_daily(req.lat, req.lon)
        soil_json = await fetch_soilgrids(req.lat, req.lon)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch weather/soil: {e}")

    prompt = risk_assessment_prompt(crop=req.crop, weather_json=weather_json, soil_json=soil_json)
    try:
        out = chat_json(system="Return JSON only.", user=prompt, model=req.model)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM unavailable right now: {e}")
    try:
        parsed = json.loads(out)
    except Exception:
        parsed = {"raw": out}
    return {
        "crop": req.crop,
        "location": {"lat": req.lat, "lon": req.lon},
        "weather_summary": summarize_weather(weather_json),
        "soil_summary": summarize_soil(soil_json),
        "weather": weather_json,
        "soil": soil_json,
        "assessment": parsed,
    }


@app.post("/diagnose-image")
async def diagnose_image(
    crop: str = Form(...),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    notes: str | None = Form(None),
    model: str = Form("gpt-4.1-mini"),
    image: UploadFile = File(...),
) -> dict:
    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty image upload.")

    weather_json = None
    soil_json = None
    weather_summary = None
    soil_summary = None
    if lat is not None and lon is not None:
        try:
            weather_json = await fetch_open_meteo_daily(lat, lon)
            soil_json = await fetch_soilgrids(lat, lon)
            weather_summary = summarize_weather(weather_json)
            soil_summary = summarize_soil(soil_json)
        except Exception:
            # Optional; still proceed with image-only diagnosis.
            pass

    image_b64 = base64.b64encode(content).decode("utf-8")
    user_text = disease_vision_user_prompt(
        crop=crop,
        lat=lat,
        lon=lon,
        weather_summary=weather_summary,
        soil_summary=soil_summary,
        extra_notes=notes,
    )

    out = chat_with_image_json(
        system=DISEASE_VISION_SYSTEM_PROMPT,
        user_text=user_text,
        image_b64=image_b64,
        model=model,
    )
    try:
        parsed = json.loads(out)
    except Exception:
        parsed = {"raw": out}
    return {
        "crop": crop,
        "location": {"lat": lat, "lon": lon},
        "weather_summary": weather_summary,
        "soil_summary": soil_summary,
        "result": parsed,
    }

