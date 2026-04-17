from __future__ import annotations

import httpx

from .settings import settings


async def fetch_open_meteo_daily(lat: float, lon: float) -> dict:
    # Free endpoint, no key. Docs: open-meteo.com
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_max,relative_humidity_2m_min,wind_speed_10m_max",
        "timezone": "auto",
        "forecast_days": 7,
    }
    async with httpx.AsyncClient(timeout=settings.open_meteo_timeout_s) as client:
        r = await client.get(url, params=params)
        r.raise_for_status()
        return r.json()


def summarize_weather(weather_json: dict) -> str:
    daily = weather_json.get("daily") or {}
    dates = daily.get("time") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    precip = daily.get("precipitation_sum") or []
    rhmax = daily.get("relative_humidity_2m_max") or []

    if not dates:
        return "No daily forecast available."

    # Summarize first + range
    n = len(dates)
    p_total = sum([float(x) for x in precip if x is not None]) if precip else 0.0
    tmax_avg = sum([float(x) for x in tmax if x is not None]) / max(1, len([x for x in tmax if x is not None])) if tmax else 0.0
    rhmax_avg = sum([float(x) for x in rhmax if x is not None]) / max(1, len([x for x in rhmax if x is not None])) if rhmax else 0.0

    return (
        f"Next {n} days: total precipitation ~{p_total:.1f} mm; "
        f"avg daily max temp ~{tmax_avg:.1f}°C; "
        f"avg daily max RH ~{rhmax_avg:.0f}%."
    )

