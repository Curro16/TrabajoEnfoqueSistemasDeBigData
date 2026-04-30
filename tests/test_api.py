"""
Unit tests for FastAPI endpoints
"""

import pytest
from fastapi.testclient import TestClient
from datetime import datetime

from src.api.main import app


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


class TestAPIEndpoints:
    """Test API endpoints"""
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()
        assert "version" in response.json()
    
    def test_health_endpoint(self, client):
        """Test health check"""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_predict_endpoint(self, client):
        """Test prediction endpoint"""
        request_data = {
            "store_id": 1,
            "product_id": 42,
            "days_ahead": 7,
            "include_confidence": True
        }
        
        response = client.post("/predict", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["store_id"] == 1
        assert data["product_id"] == 42
        assert "predictions" in data
        assert len(data["predictions"]) == 7
    
    def test_predict_invalid_days(self, client):
        """Test prediction with invalid days_ahead"""
        request_data = {
            "store_id": 1,
            "product_id": 42,
            "days_ahead": 400,  # Invalid (>365)
            "include_confidence": True
        }
        
        response = client.post("/predict", json=request_data)
        assert response.status_code == 422  # Validation error
    
    def test_recommend_stock_endpoint(self, client):
        """Test stock recommendation endpoint"""
        request_data = {
            "store_id": 1,
            "product_id": 42,
            "current_stock": 500,
            "lead_time_days": 7,
            "safety_stock_days": 3
        }
        
        response = client.post("/recommend_stock", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["store_id"] == 1
        assert data["product_id"] == 42
        assert "recommended_order_quantity" in data
        assert "risk_level" in data
        assert data["risk_level"] in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    
    def test_batch_predict(self, client):
        """Test batch prediction endpoint"""
        request_data = {
            "requests": [
                {"store_id": 1, "product_id": 42, "days_ahead": 3, "include_confidence": True},
                {"store_id": 1, "product_id": 43, "days_ahead": 5, "include_confidence": False}
            ],
            "async_processing": False
        }
        
        response = client.post("/predict/batch", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert data["total_requests"] == 2
        assert data["successful"] == 2
        assert len(data["results"]) == 2
    
    def test_model_info_endpoint(self, client):
        """Test model info endpoint"""
        response = client.get("/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "active_models" in data
        assert "model_metadata" in data
        assert "default_model" in data