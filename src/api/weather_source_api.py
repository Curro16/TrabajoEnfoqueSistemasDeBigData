"""
API de Clima - SIMULA UNA FUENTE EXTERNA DE DATOS
Esto actúa como si fuera una API real de meteorología
"""

from fastapi import FastAPI
from datetime import datetime
import random

app = FastAPI(title="External Weather API - Source")

@app.get("/api/weather/current")
async def get_current_weather():
    """Endpoints que SIMULA datos de clima externos"""
    return {
        "source": "OpenWeatherMap API",
        "data": {
            "temperature": round(random.uniform(5, 35), 1),
            "precipitation": round(random.uniform(0, 20), 1),
            "humidity": random.randint(30, 90),
            "condition": random.choice(["Sunny", "Cloudy", "Rainy", "Snowy"]),
            "wind_speed": round(random.uniform(0, 30), 1),
            "timestamp": datetime.now().isoformat()
        }
    }

@app.get("/api/weather/forecast/{days}")
async def get_forecast(days: int):
    """Pronóstico para N días"""
    forecast = []
    for i in range(days):
        forecast.append({
            "day": i + 1,
            "temperature_high": round(random.uniform(15, 35), 1),
            "temperature_low": round(random.uniform(0, 15), 1),
            "rain_probability": random.randint(0, 100)
        })
    return {"source": "WeatherAPI", "forecast": forecast}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
    print("🌤️ Weather API Source running on http://localhost:8001")