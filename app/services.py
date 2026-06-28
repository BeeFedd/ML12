import joblib
import pandas as pd
import os
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class ModelService:
    def __init__(self, model_path: str = "best_rf_pipeline.pkl"):
        self.model_path = model_path
        self.model = None

    def load_model(self):
        if not os.path.exists(self.model_path):
            logger.error(f"Модель не найдена по пути: {self.model_path}")
            return False
            
        try:
            self.model = joblib.load(self.model_path)
            logger.info("Модель успешно загружена.")
            return True
        except Exception as e:
            logger.error(f"Ошибка при загрузке модели: {e}")
            return False

    def predict(self, features: dict) -> Dict[str, Any]:
        if self.model is None:
            raise ValueError("Модель не загружена.")
            
        try:
            # Преобразуем словарь признаков в DataFrame, так как пайплайн ожидает pandas DataFrame
            df_features = pd.DataFrame([features])
            
            # Получаем вероятность класса 1 (вовремя)
            probability_on_time = self.model.predict_proba(df_features)[0][1]
            
            # Получаем предсказанный класс
            predicted_class = int(self.model.predict(df_features)[0])
            
            return {
                "probability_on_time": round(float(probability_on_time), 4),
                "class": predicted_class
            }
        except Exception as e:
            logger.error(f"Ошибка при предсказании: {e}")
            raise RuntimeError("Ошибка при выполнении предсказания.") from e

model_service = ModelService()
