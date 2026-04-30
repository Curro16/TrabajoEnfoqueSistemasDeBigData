"""
Unit tests for forecasting models
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.models.prophet_model import ProphetForecaster
from src.models.random_forest_model import RandomForestForecaster
from src.models.model_evaluator import ModelEvaluator


class TestProphetModel:
    """Test Prophet forecasting model"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample time series data"""
        dates = pd.date_range('2024-01-01', periods=100, freq='D')
        sales = 100 + np.cumsum(np.random.normal(0, 1, 100)) + 10 * np.sin(np.arange(100) * 2 * np.pi / 7)
        df = pd.DataFrame({'date': dates, 'sales_quantity': sales})
        return df
    
    @pytest.fixture
    def prophet(self):
        return ProphetForecaster()
    
    def test_prophet_prepare_data(self, prophet, sample_data):
        """Test data preparation for Prophet"""
        prepared = prophet.prepare_data(sample_data, target_col='sales_quantity')
        assert 'ds' in prepared.columns
        assert 'y' in prepared.columns
        assert len(prepared) == len(sample_data)
    
    def test_prophet_train_and_predict(self, prophet, sample_data):
        """Test model training and prediction"""
        prepared = prophet.prepare_data(sample_data[:80], target_col='sales_quantity')
        prophet.train(prepared, tune_hyperparams=False)
        
        # Test prediction
        future = prophet.model.make_future_dataframe(periods=20)
        forecast = prophet.model.predict(future)
        
        assert len(forecast) == 100  # 80 historical + 20 future
        assert 'yhat' in forecast.columns


class TestRandomForestModel:
    """Test Random Forest model"""
    
    @pytest.fixture
    def sample_features(self):
        """Create sample feature set"""
        np.random.seed(42)
        X = pd.DataFrame({
            'day_of_week': np.random.randint(0, 7, 500),
            'month': np.random.randint(1, 13, 500),
            'is_weekend': np.random.choice([0, 1], 500),
            'temperature': np.random.normal(20, 10, 500),
            'discount': np.random.uniform(0, 0.3, 500)
        })
        y = pd.Series(
            100 + X['is_weekend'] * 30 + X['discount'] * 200 + np.random.normal(0, 15, 500)
        ).clip(lower=0)
        return X, y
    
    @pytest.fixture
    def rf_model(self):
        return RandomForestForecaster()
    
    def test_prepare_features(self, rf_model, sample_features):
        """Test feature preparation"""
        X, y = sample_features
        X_prepared, y_prepared = rf_model.prepare_features(pd.concat([X, y], axis=1))
        assert len(X_prepared) == len(y_prepared)
    
    def test_train_and_predict(self, rf_model, sample_features):
        """Test training and prediction"""
        X, y = sample_features
        
        # Split
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Train
        rf_model.train(X_train, y_train, tune_hyperparams=False)
        
        # Predict
        predictions = rf_model.predict(X_test)
        
        assert len(predictions) == len(X_test)
        assert all(p >= 0 for p in predictions)


class TestModelEvaluator:
    """Test model evaluation utilities"""
    
    @pytest.fixture
    def evaluator(self):
        return ModelEvaluator()
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions"""
        y_true = np.array([100, 110, 120, 115, 125, 130, 128, 135, 140, 138])
        y_pred1 = np.array([102, 108, 118, 117, 123, 132, 126, 137, 138, 140])
        y_pred2 = np.array([98, 112, 121, 114, 126, 128, 130, 134, 142, 136])
        return y_true, {'Model_A': y_pred1, 'Model_B': y_pred2}
    
    def test_calculate_metrics(self, evaluator, sample_predictions):
        """Test metric calculation"""
        y_true, preds = sample_predictions
        metrics = evaluator.calculate_metrics(y_true, preds['Model_A'])
        
        assert 'MAE' in metrics
        assert 'RMSE' in metrics
        assert 'R2' in metrics
        assert 'MAPE' in metrics
        assert metrics['MAE'] >= 0
    
    def test_compare_models(self, evaluator, sample_predictions):
        """Test model comparison"""
        y_true, preds = sample_predictions
        comparison = evaluator.compare_models(preds, y_true)
        
        assert len(comparison) == 2
        assert 'Model' in comparison.columns
        assert 'RMSE' in comparison.columns
    
    def test_generate_report(self, evaluator, sample_predictions):
        """Test report generation"""
        y_true, preds = sample_predictions
        metrics = evaluator.calculate_metrics(y_true, preds['Model_A'])
        report = evaluator.generate_report(metrics, "TestModel")
        
        assert "TestModel" in report
        assert "MAE" in report
        assert "R²" in report