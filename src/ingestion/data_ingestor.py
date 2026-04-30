"""
Data Ingestor Module
Automatically ingests data from multiple sources (CSV, SQL, APIs)
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, to_timestamp, lit
import logging
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd
from sqlalchemy import create_engine
import yaml

from src.ingestion.spark_session import SparkSessionManager
from src.ingestion.schema_validator import SchemaValidator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataIngestor:
    """
    Automatic data ingestion from multiple sources including:
    - CSV files (sales, promotions, weather, holidays)
    - SQL databases (PostgreSQL inventory)
    - External APIs (weather, economic indicators)
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize DataIngestor with configuration
        
        Args:
            config_path: Path to YAML configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.spark = SparkSessionManager.get_session(
            app_name=self.config['spark']['app_name'],
            config=self.config['spark'].get('config', {})
        )
        self.schema_validator = SchemaValidator()
        self.ingested_data = {}
        
        logger.info("DataIngestor initialized successfully")
    
    def ingest_all_sources(self) -> Dict[str, DataFrame]:
        """
        Ingest data from all configured sources automatically
        
        Returns:
            Dictionary with DataFrames for each data source
        """
        logger.info("Starting ingestion from all data sources")
        
        # Ingest sales history
        self.ingested_data['sales'] = self.ingest_sales_history()
        
        # Ingest promotion data
        self.ingested_data['promotions'] = self.ingest_promotions()
        
        # Ingest weather data
        self.ingested_data['weather'] = self.ingest_weather_data()
        
        # Ingest holidays
        self.ingested_data['holidays'] = self.ingest_holidays()
        
        # Ingest from PostgreSQL
        self.ingested_data['inventory'] = self.ingest_postgresql_data()
        
        logger.info(f"Successfully ingested {len(self.ingested_data)} data sources")
        return self.ingested_data
    
    def ingest_sales_history(self) -> DataFrame:
        """
        Ingest sales history from CSV files
        
        Returns:
            Spark DataFrame with sales data
        """
        logger.info("Ingesting sales history data")
        
        sales_path = self.config['data_sources']['sales']['path']
        
        try:
            # Read CSV with automatic schema inference
            df = self.spark.read.csv(sales_path, header=True, inferSchema=True)
            
            # Validate schema
            expected_schema = {
                'store_id': 'int',
                'product_id': 'int',
                'date': 'date',
                'sales_quantity': 'int',
                'unit_price': 'double',
                'total_sales': 'double',
                'customer_count': 'int'
            }
            
            df = self.schema_validator.validate_and_fix(df, expected_schema)
            
            # Add processing metadata
            df = df.withColumn('ingestion_timestamp', lit(datetime.now()))
            df = df.withColumn('data_source', lit('sales_csv'))
            
            logger.info(f"Sales data ingested: {df.count()} records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to ingest sales data: {str(e)}")
            raise
    
    def ingest_promotions(self) -> DataFrame:
        """
        Ingest promotion data from CSV
        
        Returns:
            Spark DataFrame with promotion data
        """
        logger.info("Ingesting promotions data")
        
        prom_path = self.config['data_sources']['promotions']['path']
        
        try:
            df = self.spark.read.csv(prom_path, header=True, inferSchema=True)
            
            # Validate promotion schema
            expected_schema = {
                'store_id': 'int',
                'product_id': 'int',
                'promotion_id': 'int',
                'start_date': 'date',
                'end_date': 'date',
                'discount_percent': 'double',
                'promotion_type': 'string'
            }
            
            df = self.schema_validator.validate_and_fix(df, expected_schema)
            df = df.withColumn('ingestion_timestamp', lit(datetime.now()))
            
            logger.info(f"Promotions data ingested: {df.count()} records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to ingest promotions data: {str(e)}")
            raise
    
    def ingest_weather_data(self) -> DataFrame:
        """
        Ingest weather data from CSV (simulated external API)
        
        Returns:
            Spark DataFrame with weather data
        """
        logger.info("Ingesting weather data")
        
        weather_path = self.config['data_sources']['weather']['path']
        
        try:
            df = self.spark.read.csv(weather_path, header=True, inferSchema=True)
            
            expected_schema = {
                'store_id': 'int',
                'date': 'date',
                'temperature': 'double',
                'precipitation': 'double',
                'humidity': 'double',
                'weather_condition': 'string'
            }
            
            df = self.schema_validator.validate_and_fix(df, expected_schema)
            df = df.withColumn('ingestion_timestamp', lit(datetime.now()))
            
            logger.info(f"Weather data ingested: {df.count()} records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to ingest weather data: {str(e)}")
            raise
    
    def ingest_holidays(self) -> DataFrame:
        """
        Ingest holiday data from CSV
        
        Returns:
            Spark DataFrame with holiday data
        """
        logger.info("Ingesting holidays data")
        
        holidays_path = self.config['data_sources']['holidays']['path']
        
        try:
            df = self.spark.read.csv(holidays_path, header=True, inferSchema=True)
            
            expected_schema = {
                'date': 'date',
                'holiday_name': 'string',
                'is_national_holiday': 'boolean',
                'is_regional_holiday': 'boolean'
            }
            
            df = self.schema_validator.validate_and_fix(df, expected_schema)
            df = df.withColumn('ingestion_timestamp', lit(datetime.now()))
            
            logger.info(f"Holidays data ingested: {df.count()} records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to ingest holidays data: {str(e)}")
            raise
    
    def ingest_postgresql_data(self) -> DataFrame:
        """
        Ingest inventory data from PostgreSQL database
        
        Returns:
            Spark DataFrame with inventory data
        """
        logger.info("Ingesting PostgreSQL inventory data")
        
        pg_config = self.config['data_sources']['postgresql']
        
        try:
            # Create connection string
            conn_str = f"postgresql://{pg_config.get('user', 'postgres')}:{pg_config.get('password', '')}@{pg_config['host']}:{pg_config['port']}/{pg_config['database']}"
            
            # Read from PostgreSQL using JDBC
            df = self.spark.read.format('jdbc').options(
                url=conn_str,
                dbtable=pg_config['table'],
                driver='org.postgresql.Driver'
            ).load()
            
            df = df.withColumn('ingestion_timestamp', lit(datetime.now()))
            df = df.withColumn('data_source', lit('postgresql'))
            
            logger.info(f"PostgreSQL data ingested: {df.count()} records")
            return df
            
        except Exception as e:
            logger.warning(f"Failed to ingest PostgreSQL data: {str(e)}")
            logger.info("Returning empty DataFrame for inventory")
            return self.spark.createDataFrame([], 
                schema="store_id int, product_id int, current_stock int, reorder_level int")
    
    def merge_all_data(self) -> DataFrame:
        """
        Merge all ingested data sources into a unified feature DataFrame
        
        Returns:
            Unified Spark DataFrame with all features
        """
        logger.info("Merging all data sources into unified dataset")
        
        if not self.ingested_data:
            self.ingest_all_sources()
        
        # Start with sales data
        merged_df = self.ingested_data['sales']
        
        # Join with promotions
        if 'promotions' in self.ingested_data:
            merged_df = merged_df.join(
                self.ingested_data['promotions'],
                on=['store_id', 'product_id'],
                how='left'
            )
        
        # Join with weather data
        if 'weather' in self.ingested_data:
            merged_df = merged_df.join(
                self.ingested_data['weather'],
                on=['store_id', 'date'],
                how='left'
            )
        
        # Add holiday flag
        if 'holidays' in self.ingested_data:
            merged_df = merged_df.join(
                self.ingested_data['holidays'].select('date', lit(1).alias('is_holiday')),
                on='date',
                how='left'
            )
            merged_df = merged_df.fillna({'is_holiday': 0})
        
        # Add inventory info
        if 'inventory' in self.ingested_data:
            merged_df = merged_df.join(
                self.ingested_data['inventory'],
                on=['store_id', 'product_id'],
                how='left'
            )
        
        logger.info(f"Merged dataset contains {merged_df.count()} records with {len(merged_df.columns)} features")
        return merged_df