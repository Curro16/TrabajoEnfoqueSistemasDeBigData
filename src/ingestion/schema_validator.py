"""
Schema Validator Module
Validates and fixes DataFrame schemas to ensure data quality
"""

from pyspark.sql import DataFrame
from pyspark.sql.types import *
import logging
from typing import Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchemaValidator:
    """
    Validates and automatically fixes DataFrame schemas for data quality
    """
    
    def validate_and_fix(self, df: DataFrame, expected_schema: Dict[str, str]) -> DataFrame:
        """
        Validate DataFrame schema and apply automatic fixes for mismatches
        
        Args:
            df: Input Spark DataFrame
            expected_schema: Dictionary mapping column names to expected types
            
        Returns:
            DataFrame with corrected schema
        """
        logger.info(f"Validating schema for {len(expected_schema)} columns")
        
        for col_name, expected_type in expected_schema.items():
            if col_name not in df.columns:
                logger.warning(f"Column {col_name} not found, adding with null values")
                from pyspark.sql.functions import lit
                df = df.withColumn(col_name, lit(None))
            
            # Type conversion based on expected type
            current_type = df.schema[col_name].dataType.typeName() if col_name in df.columns else None
            
            if current_type and current_type != expected_type:
                logger.info(f"Converting column {col_name} from {current_type} to {expected_type}")
                df = self._convert_column_type(df, col_name, expected_type)
        
        return df
    
    def _convert_column_type(self, df: DataFrame, col_name: str, target_type: str) -> DataFrame:
        """
        Convert a column to the target data type
        
        Args:
            df: Input DataFrame
            col_name: Column name to convert
            target_type: Target data type (int, double, string, date, boolean)
            
        Returns:
            DataFrame with converted column
        """
        from pyspark.sql.functions import col, to_date
        
        if target_type == 'int':
            return df.withColumn(col_name, col(col_name).cast(IntegerType()))
        elif target_type == 'double':
            return df.withColumn(col_name, col(col_name).cast(DoubleType()))
        elif target_type == 'string':
            return df.withColumn(col_name, col(col_name).cast(StringType()))
        elif target_type == 'date':
            return df.withColumn(col_name, to_date(col(col_name)))
        elif target_type == 'boolean':
            return df.withColumn(col_name, col(col_name).cast(BooleanType()))
        else:
            logger.warning(f"Unknown target type: {target_type}")
            return df