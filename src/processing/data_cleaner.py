"""
Data Cleaner Module
Handles data quality operations: missing values, outliers, duplicates, consistency
"""

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, when, mean, stddev, abs as spark_abs
import logging
from typing import List, Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Data quality cleaning operations for sales forecasting
    - Missing value imputation
    - Outlier detection and treatment
    - Duplicate removal
    - Data consistency checks
    """
    
    def __init__(self):
        logger.info("DataCleaner initialized")
    
    def remove_duplicates(self, df: DataFrame, subset: Optional[List[str]] = None) -> DataFrame:
        """
        Remove duplicate records
        
        Args:
            df: Input DataFrame
            subset: Columns to consider for duplicate detection
            
        Returns:
            DataFrame with duplicates removed
        """
        initial_count = df.count()
        
        if subset:
            df_cleaned = df.dropDuplicates(subset)
        else:
            df_cleaned = df.dropDuplicates()
        
        final_count = df_cleaned.count()
        removed = initial_count - final_count
        
        logger.info(f"Removed {removed} duplicate records")
        return df_cleaned
    
    def handle_missing_values(self, df: DataFrame, 
                             numeric_strategy: str = 'median',
                             categorical_strategy: str = 'mode') -> DataFrame:
        """
        Handle missing values in DataFrame
        
        Args:
            df: Input DataFrame
            numeric_strategy: Strategy for numeric columns ('mean', 'median', 'zero', 'ffill')
            categorical_strategy: Strategy for categorical columns ('mode', 'constant', 'drop')
            
        Returns:
            DataFrame with handled missing values
        """
        logger.info(f"Handling missing values - Numeric: {numeric_strategy}, Categorical: {categorical_strategy}")
        
        # Get column types
        numeric_cols = [c for c, t in df.dtypes if t in ['int', 'double', 'float', 'bigint']]
        categorical_cols = [c for c, t in df.dtypes if t == 'string']
        
        # Process numeric columns
        for col_name in numeric_cols:
            null_count = df.filter(col(col_name).isNull()).count()
            if null_count > 0:
                if numeric_strategy == 'mean':
                    mean_val = df.select(mean(col(col_name))).collect()[0][0]
                    df = df.fillna({col_name: mean_val if mean_val else 0})
                elif numeric_strategy == 'median':
                    median_val = df.approxQuantile(col_name, [0.5], 0.01)[0]
                    df = df.fillna({col_name: median_val if median_val else 0})
                elif numeric_strategy == 'zero':
                    df = df.fillna({col_name: 0})
                elif numeric_strategy == 'ffill':
                    from pyspark.sql.window import Window
                    window = Window.orderBy('date').rowsBetween(-1, 0)
                    df = df.withColumn(col_name, when(col(col_name).isNull(), 
                                                      lag(col_name, 1).over(window))
                                      .otherwise(col(col_name)))
                logger.info(f"Filled {null_count} missing values in column: {col_name}")
        
        # Process categorical columns
        for col_name in categorical_cols:
            null_count = df.filter(col(col_name).isNull()).count()
            if null_count > 0:
                if categorical_strategy == 'mode':
                    mode_val = df.groupBy(col_name).count().orderBy('count', ascending=False).first()
                    if mode_val:
                        df = df.fillna({col_name: mode_val[0]})
                elif categorical_strategy == 'constant':
                    df = df.fillna({col_name: 'unknown'})
                logger.info(f"Filled {null_count} missing values in column: {col_name}")
        
        return df
    
    def detect_outliers(self, df: DataFrame, column: str, 
                       method: str = 'iqr', threshold: float = 3.0) -> DataFrame:
        """
        Detect outliers in a numeric column
        
        Args:
            df: Input DataFrame
            column: Column to check
            method: Detection method ('iqr', 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outlier flag column added
        """
        logger.info(f"Detecting outliers in column: {column} using {method}")
        
        if method == 'iqr':
            # Calculate quartiles
            quantiles = df.approxQuantile(column, [0.25, 0.75], 0.01)
            q1 = quantiles[0]
            q3 = quantiles[1]
            iqr = q3 - q1
            
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            df = df.withColumn(f'{column}_is_outlier', 
                              (col(column) < lower_bound) | (col(column) > upper_bound))
            
        elif method == 'zscore':
            # Calculate mean and stddev
            mean_val = df.select(mean(col(column))).collect()[0][0]
            std_val = df.select(stddev(col(column))).collect()[0][0]
            
            if std_val > 0:
                df = df.withColumn(f'{column}_zscore', 
                                  spark_abs((col(column) - mean_val) / std_val))
                df = df.withColumn(f'{column}_is_outlier', 
                                  col(f'{column}_zscore') > threshold)
            else:
                df = df.withColumn(f'{column}_is_outlier', col(column).isNull())
        
        outlier_count = df.filter(col(f'{column}_is_outlier') == True).count()
        logger.info(f"Found {outlier_count} outliers in column: {column}")
        
        return df
    
    def treat_outliers(self, df: DataFrame, column: str, 
                      treatment: str = 'cap') -> DataFrame:
        """
        Treat outliers using specified method
        
        Args:
            df: Input DataFrame
            column: Column to treat
            treatment: Treatment method ('cap', 'remove', 'mean')
            
        Returns:
            DataFrame with treated outliers
        """
        logger.info(f"Treating outliers in column: {column} using {treatment}")
        
        if treatment == 'cap':
            # Calculate percentile bounds
            percentiles = df.approxQuantile(column, [0.01, 0.99], 0.01)
            lower_bound = percentiles[0]
            upper_bound = percentiles[1]
            
            df = df.withColumn(column, 
                              when(col(column) < lower_bound, lower_bound)
                              .when(col(column) > upper_bound, upper_bound)
                              .otherwise(col(column)))
            
        elif treatment == 'remove':
            if f'{column}_is_outlier' in df.columns:
                df = df.filter(col(f'{column}_is_outlier') == False)
            else:
                df = self.detect_outliers(df, column)
                df = df.filter(col(f'{column}_is_outlier') == False)
            df = df.drop(f'{column}_is_outlier')
            
        elif treatment == 'mean':
            mean_val = df.select(mean(col(column))).collect()[0][0]
            df = df.withColumn(column, 
                              when(col(f'{column}_is_outlier'), mean_val)
                              .otherwise(col(column)))
        
        return df
    
    def validate_data_types(self, df: DataFrame, 
                           expected_types: dict) -> Tuple[DataFrame, List[str]]:
        """
        Validate and convert data types to expected formats
        
        Args:
            df: Input DataFrame
            expected_types: Dictionary mapping column names to expected types
            
        Returns:
            Tuple of (DataFrame with corrected types, list of conversion errors)
        """
        logger.info("Validating data types")
        errors = []
        
        for col_name, expected_type in expected_types.items():
            if col_name in df.columns:
                current_type = df.schema[col_name].dataType.typeName()
                if current_type != expected_type:
                    try:
                        if expected_type == 'date':
                            df = df.withColumn(col_name, col(col_name).cast('date'))
                        elif expected_type == 'int':
                            df = df.withColumn(col_name, col(col_name).cast('int'))
                        elif expected_type == 'double':
                            df = df.withColumn(col_name, col(col_name).cast('double'))
                        elif expected_type == 'boolean':
                            df = df.withColumn(col_name, col(col_name).cast('boolean'))
                        logger.info(f"Converted {col_name}: {current_type} -> {expected_type}")
                    except Exception as e:
                        errors.append(f"Failed to convert {col_name}: {str(e)}")
        
        return df, errors
    
    def clean_all(self, df: DataFrame) -> DataFrame:
        """
        Apply all cleaning operations in sequence
        
        Args:
            df: Input DataFrame
            
        Returns:
            Fully cleaned DataFrame
        """
        logger.info("Starting complete data cleaning pipeline")
        
        # Remove duplicates
        df = self.remove_duplicates(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Detect and treat outliers for numeric columns
        numeric_cols = [c for c, t in df.dtypes if t in ['int', 'double', 'float']]
        for col_name in numeric_cols[:5]:  # Limit to avoid too many logs
            df = self.detect_outliers(df, col_name)
            df = self.treat_outliers(df, col_name, 'cap')
            df = df.drop(f'{col_name}_is_outlier')
            if f'{col_name}_zscore' in df.columns:
                df = df.drop(f'{col_name}_zscore')
        
        logger.info(f"Data cleaning complete. Final shape: {df.count()} rows, {len(df.columns)} columns")
        return df