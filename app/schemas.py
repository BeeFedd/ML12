from pydantic import BaseModel, Field, field_validator

class OrderFeatures(BaseModel):
    store_id: float = Field(..., description="Идентификатор ресторана/магазина", example=5014.0)
    price: float = Field(..., description="Суммарная базовая цена заказа", example=120.5)
    profit: float = Field(..., description="Прибыль с заказа", example=20.0)
    delivery_distance: float = Field(..., description="Дистанция доставки в метрах", example=1500.0)
    planned_prep_time: float = Field(..., description="Запланированное время приготовления в секундах", example=900.0)
    region_id: float = Field(..., description="Идентификатор региона", example=1.0)
    order_price: float = Field(..., description="Итоговая стоимость заказа", example=150.0)
    items_count: float = Field(..., description="Количество позиций в заказе", example=2.0)

    @field_validator('price', 'profit', 'delivery_distance', 'planned_prep_time', 'order_price', 'items_count')
    def check_positive_values(cls, v):
        if v < 0:
            raise ValueError("Значение должно быть неотрицательным")
        return v

class PredictionResponse(BaseModel):
    probability_on_time: float = Field(..., description="Вероятность того, что заказ будет приготовлен вовремя", example=0.82)
    class_label: int = Field(..., alias="class", description="Предсказанный класс (1 - вовремя, 0 - с опозданием)", example=1)

    class Config:
        populate_by_name = True
