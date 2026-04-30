"""
AWS S3 Manager Module
Handles data persistence to S3 buckets
"""

import boto3
import pandas as pd
import logging
from typing import Optional, List
from io import BytesIO, StringIO
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class S3Manager:
    """
    Manages AWS S3 operations for data storage and retrieval
    """
    
    def __init__(self, bucket_name: str = "superfresh-forecast-data", region: str = "us-east-1"):
        """
        Initialize S3 manager
        
        Args:
            bucket_name: S3 bucket name
            region: AWS region
        """
        self.bucket_name = bucket_name
        self.region = region
        self.s3_client = boto3.client('s3', region_name=region)
        self.s3_resource = boto3.resource('s3', region_name=region)
        
        # Ensure bucket exists
        self._ensure_bucket_exists()
        
        logger.info(f"S3Manager initialized for bucket: {bucket_name}")
    
    def _ensure_bucket_exists(self):
        """Create bucket if it doesn't exist"""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} already exists")
        except:
            try:
                if self.region == 'us-east-1':
                    self.s3_client.create_bucket(Bucket=self.bucket_name)
                else:
                    self.s3_client.create_bucket(
                        Bucket=self.bucket_name,
                        CreateBucketConfiguration={'LocationConstraint': self.region}
                    )
                logger.info(f"Created bucket: {self.bucket_name}")
            except Exception as e:
                logger.error(f"Failed to create bucket: {str(e)}")
                raise
    
    def upload_dataframe(self, df: pd.DataFrame, key: str, format: str = 'csv') -> bool:
        """
        Upload pandas DataFrame to S3
        
        Args:
            df: DataFrame to upload
            key: S3 object key
            format: File format ('csv', 'parquet', 'json')
            
        Returns:
            True if successful
        """
        try:
            if format == 'csv':
                csv_buffer = StringIO()
                df.to_csv(csv_buffer, index=False)
                self.s3_client.put_object(
                    Bucket=self.bucket_name,
                    Key=key,
                    Body=csv_buffer.getvalue()
                )
            elif format == 'parquet':
                parquet_buffer = BytesIO()
                df.to_parquet(parquet_buffer, index=False)
                self.s3_client.put_object(
                    Bucket=self.bucket_name,
                    Key=key,
                    Body=parquet_buffer.getvalue()
                )
            elif format == 'json':
                json_buffer = StringIO()
                df.to_json(json_buffer, orient='records', date_format='iso')
                self.s3_client.put_object(
                    Bucket=self.bucket_name,
                    Key=key,
                    Body=json_buffer.getvalue()
                )
            
            logger.info(f"Uploaded DataFrame to s3://{self.bucket_name}/{key}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to upload DataFrame: {str(e)}")
            return False
    
    def download_dataframe(self, key: str, format: str = 'csv') -> Optional[pd.DataFrame]:
        """
        Download DataFrame from S3
        
        Args:
            key: S3 object key
            format: File format
            
        Returns:
            DataFrame or None
        """
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            
            if format == 'csv':
                df = pd.read_csv(response['Body'])
            elif format == 'parquet':
                df = pd.read_parquet(response['Body'])
            elif format == 'json':
                df = pd.read_json(response['Body'])
            
            logger.info(f"Downloaded DataFrame from s3://{self.bucket_name}/{key}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to download DataFrame: {str(e)}")
            return None
    
    def upload_file(self, local_path: str, key: str) -> bool:
        """
        Upload local file to S3
        
        Args:
            local_path: Local file path
            key: S3 object key
            
        Returns:
            True if successful
        """
        try:
            self.s3_client.upload_file(local_path, self.bucket_name, key)
            logger.info(f"Uploaded file to s3://{self.bucket_name}/{key}")
            return True
        except Exception as e:
            logger.error(f"Failed to upload file: {str(e)}")
            return False
    
    def download_file(self, key: str, local_path: str) -> bool:
        """
        Download file from S3
        
        Args:
            key: S3 object key
            local_path: Local file path
            
        Returns:
            True if successful
        """
        try:
            self.s3_client.download_file(self.bucket_name, key, local_path)
            logger.info(f"Downloaded file from s3://{self.bucket_name}/{key}")
            return True
        except Exception as e:
            logger.error(f"Failed to download file: {str(e)}")
            return False
    
    def list_objects(self, prefix: str = "") -> List[str]:
        """
        List objects in bucket with given prefix
        
        Args:
            prefix: Key prefix to filter
            
        Returns:
            List of object keys
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )
            
            objects = [obj['Key'] for obj in response.get('Contents', [])]
            logger.info(f"Found {len(objects)} objects with prefix '{prefix}'")
            return objects
            
        except Exception as e:
            logger.error(f"Failed to list objects: {str(e)}")
            return []
    
    def delete_object(self, key: str) -> bool:
        """
        Delete object from S3
        
        Args:
            key: S3 object key
            
        Returns:
            True if successful
        """
        try:
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=key)
            logger.info(f"Deleted s3://{self.bucket_name}/{key}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete object: {str(e)}")
            return False
    
    def save_model_json(self, model_metadata: dict, key: str) -> bool:
        """
        Save model metadata as JSON to S3
        
        Args:
            model_metadata: Dictionary with model information
            key: S3 object key
            
        Returns:
            True if successful
        """
        try:
            json_str = json.dumps(model_metadata, indent=2, default=str)
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=json_str,
                ContentType='application/json'
            )
            logger.info(f"Saved model metadata to s3://{self.bucket_name}/{key}")
            return True
        except Exception as e:
            logger.error(f"Failed to save model metadata: {str(e)}")
            return False
    
    def load_model_json(self, key: str) -> Optional[dict]:
        """
        Load model metadata from S3
        
        Args:
            key: S3 object key
            
        Returns:
            Dictionary with model information or None
        """
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            model_metadata = json.loads(response['Body'].read().decode('utf-8'))
            logger.info(f"Loaded model metadata from s3://{self.bucket_name}/{key}")
            return model_metadata
        except Exception as e:
            logger.error(f"Failed to load model metadata: {str(e)}")
            return None
    
    def get_presigned_url(self, key: str, expiration: int = 3600) -> Optional[str]:
        """
        Generate presigned URL for temporary access
        
        Args:
            key: S3 object key
            expiration: URL expiration in seconds
            
        Returns:
            Presigned URL or None
        """
        try:
            url = self.s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self.bucket_name, 'Key': key},
                ExpiresIn=expiration
            )
            logger.info(f"Generated presigned URL for {key}, expires in {expiration}s")
            return url
        except Exception as e:
            logger.error(f"Failed to generate presigned URL: {str(e)}")
            return None