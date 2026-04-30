"""
API de Festivos - SIMULA UNA FUENTE EXTERNA DE DATOS
"""

from fastapi import FastAPI
from datetime import datetime

app = FastAPI(title="External Holidays API - Source")

# Base de datos simulada de festivos
HOLIDAYS_DB = {
    2024: [
        {"date": "2024-01-01", "name": "New Year's Day", "type": "national"},
        {"date": "2024-04-01", "name": "Easter Monday", "type": "regional"},
        {"date": "2024-05-01", "name": "Labour Day", "type": "national"},
        {"date": "2024-12-25", "name": "Christmas Day", "type": "national"},
        {"date": "2024-12-26", "name": "Boxing Day", "type": "regional"},
    ],
    2025: [
        {"date": "2025-01-01", "name": "New Year's Day", "type": "national"},
        {"date": "2025-12-25", "name": "Christmas Day", "type": "national"},
    ]
}

@app.get("/api/holidays/{year}")
async def get_holidays(year: int):
    """Obtener festivos de un año específico"""
    return {
        "source": "CalendarAPI",
        "year": year,
        "holidays": HOLIDAYS_DB.get(year, []),
        "total": len(HOLIDAYS_DB.get(year, []))
    }

@app.get("/api/holidays/check/{date}")
async def check_holiday(date: str):
    """Verificar si una fecha específica es festivo"""
    year = int(date[:4])
    holidays = HOLIDAYS_DB.get(year, [])
    for h in holidays:
        if h["date"] == date:
            return {"date": date, "is_holiday": True, "name": h["name"], "type": h["type"]}
    return {"date": date, "is_holiday": False}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
    print("📅 Holidays API Source running on http://localhost:8002")