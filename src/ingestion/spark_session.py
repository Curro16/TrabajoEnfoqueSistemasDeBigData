"""
Spark Session Manager Module
Handles creation and configuration of Spark sessions for big data processing
"""

from pyspark.sql import SparkSession
from pyspark.conf import SparkConf
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SparkSessionManager:
    """
    Singleton manager for Spark sessions with optimized configuration
    for big data processing in SuperFresh forecasting system
    """
    
    _instance: Optional[SparkSession] = None
    
    @classmethod
    def get_session(cls, app_name: str = "SuperFreshForecast", 
                   config: Optional[dict] = None) -> SparkSession:
        """
        Get or create a Spark session with the specified configuration
        
        Args:
            app_name: Name of the Spark application
            config: Dictionary with Spark configuration parameters
            
        Returns:
            Configured SparkSession instance
        """
        if cls._instance is None:
            cls._instance = cls._create_session(app_name, config)
        return cls._instance
    
    @classmethod
    def _create_session(cls, app_name: str, config: Optional[dict]) -> SparkSession:
        """
        Create a new Spark session with optimized settings for data processing
        
        Args:
            app_name: Name of the Spark application
            config: Dictionary with Spark configuration parameters
            
        Returns:
            New SparkSession instance
        """
        logger.info(f"Creating Spark session: {app_name}")
        
        spark_conf = SparkConf().setAppName(app_name)
        
        # Default optimizations for big data processing
        spark_conf.set("spark.sql.adaptive.enabled", "true")
        spark_conf.set("spark.sql.adaptive.coalescePartitions.enabled", "true")
        spark_conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
        spark_conf.set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        spark_conf.set("spark.sql.shuffle.partitions", "200")
        
        # Apply custom configuration if provided
        if config:
            for key, value in config.items():
                spark_conf.set(key, str(value))
        
        # Create and return the session
        spark = SparkSession.builder.config(conf=spark_conf).getOrCreate()
        
        logger.info(f"Spark session created successfully. Version: {spark.version}")
        return spark
    
    @classmethod
    def stop_session(cls):
        """Stop the Spark session if it exists"""
        if cls._instance:
            cls._instance.stop()
            cls._instance = None
            logger.info("Spark session stopped")