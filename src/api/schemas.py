"""
API Data Models (Pydantic Schemas)
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from datetime import datetime, date
from enum import Enum


class PredictionRequest(BaseModel):
    """Request model for sales prediction"""
    store_id: int = Field(..., ge=1, description="Store identifier")
    product_id: int = Field(..., ge=1, description="Product identifier")
    days_ahead: int = Field(30, ge=1, le=365, description="Number of days to predict")
    include_confidence: bool = Field(True, description="Include confidence intervals")
    
    @validator('days_ahead')
    def validate_days_ahead(cls, v):
        if v < 1 or v > 365:
            raise ValueError('days_ahead must be between 1 and 365')
        return v


class PredictionResult(BaseModel):
    """Individual prediction result"""
    date: datetime
    predicted_sales: float = Field(..., ge=0, description="Predicted sales quantity")
    lower_bound: Optional[float] = Field(None, description="95% confidence lower bound")
    upper_bound: Optional[float] = Field(None, description="95% confidence upper bound")


class PredictionResponse(BaseModel):
    """Response model for sales prediction"""
    store_id: int
    product_id: int
    predictions: List[PredictionResult]
    model_used: str = Field(..., description="Model that generated predictions")
    metrics: Optional[Dict[str, float]] = Field(None, description="Model performance metrics")
    timestamp: datetime = Field(default_factory=datetime.now)


class StockRecommendationRequest(BaseModel):
    """Request model for stock recommendations"""
    store_id: int = Field(..., ge=1)
    product_id: int = Field(..., ge=1)
    current_stock: int = Field(..., ge=0, description="Current inventory level")
    lead_time_days: int = Field(7, ge=1, le=30, description="Supplier lead time in days")
    safety_stock_days: int = Field(3, ge=0, le=14, description="Safety stock coverage in days")
    reorder_quantity_min: Optional[int] = Field(None, ge=1, description="Minimum order quantity")
    reorder_quantity_max: Optional[int] = Field(None, ge=1, description="Maximum order quantity")
    
    @validator('lead_time_days')
    def validate_lead_time(cls, v):
        if v < 1:
            raise ValueError('lead_time_days must be at least 1')
        return v


class StockRecommendationResponse(BaseModel):
    """Response model for stock recommendations"""
    store_id: int
    product_id: int
    current_stock: int
    predicted_daily_sales: float
    predicted_weekly_sales: float
    recommended_order_quantity: int
    reorder_point: int
    safety_stock_level: int
    days_until_out_of_stock: int
    risk_level: str = Field(..., description="CRITICAL/HIGH/MEDIUM/LOW")
    recommendations: List[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=datetime.now)


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions"""
    requests: List[PredictionRequest]
    async_processing: bool = Field(False, description="Process asynchronously")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    total_requests: int
    successful: int
    failed: int
    results: List[PredictionResponse]
    processed_at: datetime


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    services: Dict[str, str]


class ForecastRequest(BaseModel):
    """Request for forecast comparison"""
    store_id: int
    product_id: int
    methods: Optional[List[str]] = Field(
        default=["prophet", "random_forest", "xgboost", "ensemble"],
        description="Forecasting methods to compare"
    )


class ForecastResponse(BaseModel):
    """Response for forecast comparison"""
    product_id: int
    store_id: int
    comparison: Dict[str, Dict[str, float]]
    recommended_method: str
    timestamp: datetime


class ModelInfoResponse(BaseModel):
    """Model information response"""
    active_models: List[str]
    model_metadata: Dict[str, Dict]
    default_model: str
    last_updated: datetime


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    detail: str
    timestamp: datetime = Field(default_factory=datetime.now)
    status_code: int


# Metric types for evaluation
class MetricType(str, Enum):
    MAE = "mae"
    RMSE = "rmse"
    R2 = "r2"
    MAPE = "mape"
    SMAPE = "smape"


class EvaluationRequest(BaseModel):
    """Request for model evaluation"""
    model_name: str
    test_data_path: Optional[str] = None
    metrics: List[MetricType] = Field(default=[MetricType.MAE, MetricType.RMSE, MetricType.R2])