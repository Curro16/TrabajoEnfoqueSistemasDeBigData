"""
Unit tests for data ingestion module
"""

import pytest
import pandas as pd
from unittest.mock import Mock, patch
from datetime import datetime

from src.ingestion.spark_session import SparkSessionManager
from src.ingestion.data_ingestor import DataIngestor
from src.ingestion.schema_validator import SchemaValidator


class TestSparkSessionManager:
    """Test Spark session management"""
    
    def test_get_session(self):
        """Test session creation"""
        spark = SparkSessionManager.get_session("test_app")
        assert spark is not None
        assert spark.version is not None
    
    def test_session_singleton(self):
        """Test that session is singleton"""
        spark1 = SparkSessionManager.get_session("test_app")
        spark2 = SparkSessionManager.get_session("test_app")
        assert spark1 is spark2
    
    def test_stop_session(self):
        """Test session stop"""
        SparkSessionManager.get_session("test_app")
        SparkSessionManager.stop_session()
        assert SparkSessionManager._instance is None


class TestDataIngestor:
    """Test data ingestion functionality"""
    
    @pytest.fixture
    def ingestor(self):
        """Create ingestor instance"""
        with patch('src.ingestion.data_ingestor.SparkSessionManager.get_session'):
            return DataIngestor("config/config.yaml")
    
    def test_ingestor_initialization(self, ingestor):
        """Test ingestor initialization"""
        assert ingestor is not None
        assert ingestor.config is not None
    
    def test_ingest_all_sources(self, ingestor):
        """Test ingestion from all sources"""
        with patch.object(ingestor, 'ingest_sales_history') as mock_sales:
            with patch.object(ingestor, 'ingest_promotions') as mock_prom:
                with patch.object(ingestor, 'ingest_weather_data') as mock_weather:
                    with patch.object(ingestor, 'ingest_holidays') as mock_holidays:
                        with patch.object(ingestor, 'ingest_postgresql_data') as mock_pg:
                            
                            mock_sales.return_value = Mock()
                            mock_prom.return_value = Mock()
                            mock_weather.return_value = Mock()
                            mock_holidays.return_value = Mock()
                            mock_pg.return_value = Mock()
                            
                            result = ingestor.ingest_all_sources()
                            assert len(result) == 5


class TestSchemaValidator:
    """Test schema validation"""
    
    @pytest.fixture
    def validator(self):
        return SchemaValidator()
    
    def test_validate_schema_success(self, validator):
        """Test successful schema validation"""
        from pyspark.sql import SparkSession
        
        spark = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
        
        df = spark.createDataFrame([
            (1, 100, "2024-01-01", 50)
        ], ["store_id", "product_id", "date", "sales"])
        
        expected = {"store_id": "int", "product_id": "int", "date": "date", "sales": "int"}
        
        result = validator.validate_and_fix(df, expected)
        assert result is not None
        spark.stop()