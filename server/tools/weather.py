import logging

import httpx

from server.tools.cache import allow_request, cache_get, cache_set

logger = logging.getLogger(__name__)

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    51: "Light drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    80: "Rain showers",
    95: "Thunderstorm",
}


async def fetch_weather(city: str) -> dict:
    city = str(city).strip()
    if not city:
        return {"error": "City name kudunga."}

    if not await allow_request("weather", limit=10, window=60):
        return {"error": "Rate limit exceeded. 1 minute apram try pannunga."}

    cache_key = f"weather:{city.lower()}"
    cached = await cache_get(cache_key)
    if isinstance(cached, dict):
        return {**cached, "cached": True}

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            geo = await client.get(GEO_URL, params={"name": city, "count": 1})
            geo.raise_for_status()
            results = geo.json().get("results") or []
            if not results:
                return {"error": f"City '{city}' kidaikkala."}

            place = results[0]
            if "latitude" not in place or "longitude" not in place:
                return {"error": f"City '{city}' coordinates kidaikkala."}

            resp = await client.get(
                WEATHER_URL,
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,wind_speed_10m,weather_code",
                },
            )
            resp.raise_for_status()
            current = resp.json().get("current") or {}
    except httpx.HTTPError as exc:
        logger.warning("Weather HTTP error for '%s': %s", city, exc)
        return {"error": "Weather data fetch panna mudiyala. Konjam neram kazhichu try pannunga."}
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("Weather parse error for '%s': %s", city, exc)
        return {"error": "Weather response format sari illa."}

    if "temperature_2m" not in current or "wind_speed_10m" not in current:
        return {"error": "Current weather details kidaikkala."}

    code = current.get("weather_code")
    data = {
        "city": place.get("name", city),
        "country": place.get("country", ""),
        "temperature_c": current["temperature_2m"],
        "wind_kmh": current["wind_speed_10m"],
        "condition": WEATHER_CODES.get(code, "Unknown"),
        "cached": False,
    }
    await cache_set(cache_key, data, ttl=600)  # 10 min cache
    return data