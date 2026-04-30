"""
Feature Engineering Module
Creates advanced features for time series forecasting
"""

from pyspark.sql import DataFrame
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import logging
from typing import List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for sales forecasting including:
    - Time-based features (day of week, month, quarter, etc.)
    - Lag features for time series
    - Rolling window statistics
    - Promotional effectiveness metrics
    """
    
    def __init__(self):
        logger.info("FeatureEngineer initialized")
    
    def create_time_features(self, df: DataFrame, date_column: str = 'date') -> DataFrame:
        """
        Create time-based features from date column
        
        Args:
            df: Input DataFrame
            date_column: Name of the date column
            
        Returns:
            DataFrame with added time features
        """
        logger.info(f"Creating time features from column: {date_column}")
        
        df = df.withColumn('day_of_week', dayofweek(col(date_column)))
        df = df.withColumn('day_of_month', dayofmonth(col(date_column)))
        df = df.withColumn('month', month(col(date_column)))
        df = df.withColumn('quarter', quarter(col(date_column)))
        df = df.withColumn('year', year(col(date_column)))
        df = df.withColumn('week_of_year', weekofyear(col(date_column)))
        df = df.withColumn('is_weekend', when(col('day_of_week').isin([1, 7]), 1).otherwise(0))
        
        # Day of year for seasonality
        df = df.withColumn('day_of_year', dayofyear(col(date_column)))
        
        # Cyclical encoding for time features
        df = df.withColumn('month_sin', sin(2 * pi() * col('month') / 12))
        df = df.withColumn('month_cos', cos(2 * pi() * col('month') / 12))
        df = df.withColumn('day_of_week_sin', sin(2 * pi() * col('day_of_week') / 7))
        df = df.withColumn('day_of_week_cos', cos(2 * pi() * col('day_of_week') / 7))
        
        logger.info("Time features created successfully")
        return df
    
    def create_lag_features(self, df: DataFrame, target_column: str = 'sales_quantity', 
                           lag_periods: List[int] = [1, 7, 14, 28, 90]) -> DataFrame:
        """
        Create lag features for time series forecasting
        
        Args:
            df: Input DataFrame
            target_column: Column to create lags for
            lag_periods: List of lag periods in days
            
        Returns:
            DataFrame with lag features
        """
        logger.info(f"Creating lag features for {target_column} with periods: {lag_periods}")
        
        # Define window partitioned by store and product
        window_spec = Window.partitionBy('store_id', 'product_id').orderBy('date')
        
        for lag in lag_periods:
            lag_col_name = f'{target_column}_lag_{lag}'
            df = df.withColumn(lag_col_name, lag(col(target_column), lag).over(window_spec))
        
        logger.info(f"Created {len(lag_periods)} lag features")
        return df
    
    def create_rolling_features(self, df: DataFrame, target_column: str = 'sales_quantity',
                               windows: List[int] = [7, 14, 30, 90]) -> DataFrame:
        """
        Create rolling window statistics (mean, std, min, max)
        
        Args:
            df: Input DataFrame
            target_column: Column to compute statistics for
            windows: List of window sizes in days
            
        Returns:
            DataFrame with rolling statistics
        """
        logger.info(f"Creating rolling features for {target_column} with windows: {windows}")
        
        window_spec = Window.partitionBy('store_id', 'product_id').orderBy('date')
        
        for window in windows:
            # Rolling mean
            mean_col = f'{target_column}_rolling_mean_{window}'
            df = df.withColumn(mean_col, 
                avg(col(target_column)).over(window_spec.rowsBetween(-window+1, 0)))
            
            # Rolling standard deviation
            std_col = f'{target_column}_rolling_std_{window}'
            df = df.withColumn(std_col,
                stddev(col(target_column)).over(window_spec.rowsBetween(-window+1, 0)))
            
            # Rolling max
            max_col = f'{target_column}_rolling_max_{window}'
            df = df.withColumn(max_col,
                max(col(target_column)).over(window_spec.rowsBetween(-window+1, 0)))
            
            # Rolling min
            min_col = f'{target_column}_rolling_min_{window}'
            df = df.withColumn(min_col,
                min(col(target_column)).over(window_spec.rowsBetween(-window+1, 0)))
        
        logger.info("Rolling features created successfully")
        return df
    
    def create_cumulative_features(self, df: DataFrame) -> DataFrame:
        """
        Create cumulative features like year-to-date sales
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with cumulative features
        """
        logger.info("Creating cumulative features")
        
        window_year = Window.partitionBy('store_id', 'product_id', 'year').orderBy('date')
        window_all = Window.partitionBy('store_id', 'product_id').orderBy('date')
        
        # Year-to-date sales
        df = df.withColumn('ytd_sales', sum('sales_quantity').over(window_year))
        
        # Cumulative sales from start
        df = df.withColumn('cumulative_sales', sum('sales_quantity').over(window_all))
        
        return df
    
    def create_price_features(self, df: DataFrame) -> DataFrame:
        """
        Create price-related features and elasticity indicators
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with price features
        """
        logger.info("Creating price features")
        
        # Price change from previous day
        window_spec = Window.partitionBy('store_id', 'product_id').orderBy('date')
        df = df.withColumn('price_change', 
            col('unit_price') - lag('unit_price', 1).over(window_spec))
        
        # Price change percentage
        df = df.withColumn('price_change_pct',
            when(col('unit_price') > 0,
                 (col('unit_price') - lag('unit_price', 1).over(window_spec)) / lag('unit_price', 1).over(window_spec)
            ).otherwise(0))
        
        # Discount indicator
        df = df.withColumn('is_discounted', when(col('discount_percent') > 0, 1).otherwise(0))
        
        # Revenue per customer (if customer_count available)
        if 'customer_count' in df.columns:
            df = df.withColumn('revenue_per_customer',
                when(col('customer_count') > 0, col('total_sales') / col('customer_count'))
                .otherwise(0))
        
        return df
    
    def create_promotion_features(self, df: DataFrame) -> DataFrame:
        """
        Create promotion effectiveness features
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with promotion features
        """
        logger.info("Creating promotion features")
        
        # Promotion duration
        if 'start_date' in df.columns and 'end_date' in df.columns:
            df = df.withColumn('promotion_duration',
                datediff(col('end_date'), col('start_date')) + 1)
        
        # Days since promotion started
        if 'start_date' in df.columns:
            df = df.withColumn('days_in_promotion',
                datediff(col('date'), col('start_date')) + 1)
            df = df.withColumn('days_in_promotion',
                when(col('days_in_promotion') < 0, 0).otherwise(col('days_in_promotion')))
        
        # Promotion intensity (high/medium/low)
        df = df.withColumn('promotion_intensity',
            when(col('discount_percent') >= 30, 'high')
            .when(col('discount_percent') >= 15, 'medium')
            .when(col('discount_percent') > 0, 'low')
            .otherwise('none'))
        
        return df
    
    def create_weather_features(self, df: DataFrame) -> DataFrame:
        """
        Create weather-related features for demand forecasting
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with weather features
        """
        logger.info("Creating weather features")
        
        # Temperature bins
        df = df.withColumn('temperature_bin',
            when(col('temperature') < 0, 'freezing')
            .when(col('temperature') < 10, 'cold')
            .when(col('temperature') < 20, 'cool')
            .when(col('temperature') < 30, 'warm')
            .otherwise('hot'))
        
        # Extreme weather indicator
        df = df.withColumn('extreme_weather',
            when((col('temperature') > 35) | (col('temperature') < -5) | (col('precipitation') > 50), 1)
            .otherwise(0))
        
        # Comfort index (simplified)
        df = df.withColumn('comfort_index',
            when(col('temperature').between(18, 24), 1)
            .when(col('temperature').between(15, 27), 0.5)
            .otherwise(0))
        
        return df
    
    def engineer_full_features(self, df: DataFrame) -> DataFrame:
        """
        Apply all feature engineering steps to create complete feature set
        
        Args:
            df: Input DataFrame with raw data
            
        Returns:
            Enhanced DataFrame with all engineered features
        """
        logger.info("Starting full feature engineering pipeline")
        
        # Apply all transformations
        df = self.create_time_features(df)
        df = self.create_lag_features(df)
        df = self.create_rolling_features(df)
        df = self.create_price_features(df)
        df = self.create_promotion_features(df)
        df = self.create_weather_features(df)
        
        # Cumulative features should be after lags
        df = self.create_cumulative_features(df)
        
        # Remove rows with null target values
        df = df.filter(col('sales_quantity').isNotNull())
        
        # Fill remaining nulls with default values
        numeric_columns = [c for c, t in df.dtypes if t in ['int', 'double', 'float']]
        for col_name in numeric_columns:
            df = df.fillna({col_name: 0})
        
        logger.info(f"Feature engineering complete. Final shape: {df.count()} rows, {len(df.columns)} columns")
        return df