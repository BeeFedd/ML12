from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import logging

from app.schemas import OrderFeatures, PredictionResponse
from app.services import model_service

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Order Scoring API",
    description="API для предсказания вероятности того, что заказ будет приготовлен вовремя",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Загрузка модели при старте приложения"""
    logger.info("Запуск приложения, попытка загрузить модель...")
    success = model_service.load_model()
    if not success:
        logger.warning("Не удалось загрузить модель. Убедитесь, что 'best_rf_pipeline.pkl' существует.")

@app.get("/health", tags=["Health"])
async def health_check():
    """Проверка состояния сервиса"""
    model_status = "loaded" if model_service.model is not None else "not_loaded"
    return {"status": "ok", "model_status": model_status}

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(features: OrderFeatures):
    """
    Эндпоинт для предсказания.
    Принимает JSON с признаками заказа.
    """
    if model_service.model is None:
        raise HTTPException(status_code=503, detail="Модель машинного обучения недоступна.")
        
    try:
        # Pydantic автоматически валидирует типы и обязательные поля
        # model_dump() конвертирует Pydantic модель обратно в словарь
        prediction = model_service.predict(features.model_dump())
        return prediction
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера при предсказании.")
    except Exception as e:
        logger.error(f"Неожиданная ошибка: {e}")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера.")

# Глобальный обработчик исключений для кастомизации валидационных ошибок можно добавить здесь.
