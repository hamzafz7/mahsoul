from __future__ import annotations

import httpx

from .settings import settings


async def fetch_soilgrids(lat: float, lon: float) -> dict:
    # SoilGrids REST API, free public. We keep it simple: topsoil properties.
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {
        "lat": lat,
        "lon": lon,
        "property": [
            "phh2o",
            "soc",
            "clay",
            "sand",
            "silt",
            "bdod",
            "cec",
        ],
        "depth": ["0-5cm", "5-15cm", "15-30cm"],
        "value": "mean",
    }
    async with httpx.AsyncClient(timeout=settings.soilgrids_timeout_s) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        return r.json()


def summarize_soil(soil_json: dict) -> str:
    props = soil_json.get("properties") or {}
    layers = props.get("layers") or []
    if not layers:
        return "No soil layers available."

    def pick(prop: str, depth: str = "0-5cm") -> float | None:
        for layer in layers:
            if layer.get("name") != prop:
                continue
            for d in layer.get("depths") or []:
                if d.get("label") == depth:
                    v = (d.get("values") or {}).get("mean")
                    try:
                        return float(v)
                    except Exception:
                        return None
        return None

    ph = pick("phh2o")
    clay = pick("clay")
    sand = pick("sand")
    soc = pick("soc")

    # Units: SoilGrids often returns scaled values; we don't over-interpret.
    parts = []
    if ph is not None:
        parts.append(f"pH(H2O)≈{ph:.1f}")
    if clay is not None:
        parts.append(f"clay(mean)≈{clay:.0f}")
    if sand is not None:
        parts.append(f"sand(mean)≈{sand:.0f}")
    if soc is not None:
        parts.append(f"SOC(mean)≈{soc:.0f}")
    return "Topsoil summary: " + (", ".join(parts) if parts else "unknown")

