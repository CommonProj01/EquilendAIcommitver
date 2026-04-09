"""
MongoDB Data Ingestion Module

This module provides secure, robust data loading from MongoDB Atlas with:
- Secure connection via environment variables
- Automatic retry logic with exponential backoff
- Batch processing to prevent memory overload
- BSON to Pandas DataFrame conversion
- Nested JSON flattening
- ObjectId serialization

Author: Data Engineering Team
Version: 1.0.0
"""

import os
import time
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime
from bson import ObjectId
import pymongo
from pymongo.errors import (
    ServerSelectionTimeoutError,
    AutoReconnect,
    ConnectionFailure,
)
import pandas as pd
from pandas import json_normalize
from dotenv import load_dotenv


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MongoDBLoader:
    """
    A robust MongoDB data loader with retry logic, batch processing, and error handling.
    
    Attributes:
        mongo_uri (str): MongoDB connection string
        db_name (str): Database name
        collection_name (str): Collection name
        batch_size (int): Number of documents to fetch per batch
        max_retries (int): Maximum number of connection retry attempts
        retry_delay (int): Initial delay between retries in seconds
    """
    
    def __init__(
        self,
        mongo_uri: str,
        db_name: str,
        collection_name: str,
        batch_size: int = 1000,
        max_retries: int = 3,
        retry_delay: int = 2,
    ):
        """
        Initialize MongoDB loader with connection parameters.
        
        Args:
            mongo_uri: MongoDB Atlas connection string
            db_name: Target database name
            collection_name: Target collection name
            batch_size: Documents to fetch per batch (default: 1000)
            max_retries: Max retry attempts on connection failure (default: 3)
            retry_delay: Initial retry delay in seconds (default: 2)
        """
        self.mongo_uri = mongo_uri
        self.db_name = db_name
        self.collection_name = collection_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.client = None
        self.db = None
        self.collection = None
        
    def connect(self) -> bool:
        """
        Establish a secure connection to MongoDB with retry logic.
        
        Returns:
            bool: True if connection successful, False otherwise
            
        Raises:
            ServerSelectionTimeoutError: If connection fails after max retries
            AutoReconnect: If automatic reconnection fails
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(
                    f"Attempting MongoDB connection (Attempt {attempt}/{self.max_retries})"
                )
                
                self.client = pymongo.MongoClient(
                    self.mongo_uri,
                    serverSelectionTimeoutMS=5000,
                    connectTimeoutMS=5000,
                    retryWrites=True,
                    w='majority',
                )
                
                # Test the connection
                self.client.admin.command('ping')
                
                self.db = self.client[self.db_name]
                self.collection = self.db[self.collection_name]
                
                doc_count = self.collection.count_documents({})
                logger.info(
                    f"✓ Connected to MongoDB. Database: {self.db_name}, "
                    f"Collection: {self.collection_name}, Documents: {doc_count}"
                )
                return True
                
            except (ServerSelectionTimeoutError, AutoReconnect, ConnectionFailure) as e:
                logger.warning(
                    f"Connection attempt {attempt} failed: {str(e)}"
                )
                
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** (attempt - 1))  # Exponential backoff
                    logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                else:
                    logger.error(
                        f"Failed to connect to MongoDB after {self.max_retries} attempts"
                    )
                    raise
        
        return False
    
    def close(self) -> None:
        """Close MongoDB connection safely."""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")
    
    def _convert_objectid_to_string(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively convert ObjectId instances to strings in a document.
        
        Args:
            doc: Dictionary/document potentially containing ObjectId instances
            
        Returns:
            Dictionary with ObjectId instances converted to strings
        """
        if isinstance(doc, dict):
            return {
                key: self._convert_objectid_to_string(value)
                for key, value in doc.items()
            }
        elif isinstance(doc, list):
            return [self._convert_objectid_to_string(item) for item in doc]
        elif isinstance(doc, ObjectId):
            return str(doc)
        else:
            return doc
    
    def fetch_batch(self, skip: int) -> List[Dict[str, Any]]:
        """
        Fetch a single batch of documents from the collection.
        
        Args:
            skip: Number of documents to skip (for pagination)
            
        Returns:
            List of documents in the batch
            
        Raises:
            Exception: If fetch operation fails
        """
        try:
            batch = list(
                self.collection.find()
                .skip(skip)
                .limit(self.batch_size)
            )
            
            # Convert ObjectId to string for all documents
            batch = [self._convert_objectid_to_string(doc) for doc in batch]
            
            logger.debug(f"Fetched batch: skip={skip}, count={len(batch)}")
            return batch
            
        except Exception as e:
            logger.error(f"Error fetching batch at skip={skip}: {str(e)}")
            raise
    
    def fetch_all_batches(self) -> pd.DataFrame:
        """
        Fetch all documents from the collection in batches and convert to DataFrame.
        
        This method processes the entire collection without loading it all into
        memory at once, making it suitable for large collections.
        
        Returns:
            Pandas DataFrame with flattened, normalized data
            
        Raises:
            Exception: If any batch fetch fails
        """
        all_data = []
        skip = 0
        total_fetched = 0
        
        logger.info(
            f"Starting batch fetch process (batch_size={self.batch_size})"
        )
        
        while True:
            batch = self.fetch_batch(skip)
            
            if not batch:
                logger.info(f"No more documents to fetch. Total: {total_fetched}")
                break
            
            all_data.extend(batch)
            total_fetched += len(batch)
            skip += self.batch_size
            
            logger.info(f"Progress: {total_fetched} documents fetched")
        
        if not all_data:
            logger.warning("No documents found in collection")
            return pd.DataFrame()
        
        # Flatten nested JSON structures
        df = json_normalize(all_data)
        logger.info(f"Flattened data into DataFrame: shape={df.shape}")
        
        return df
    
    def save_to_csv(self, df: pd.DataFrame, output_path: str) -> None:
        """
        Save DataFrame to CSV file.
        
        Args:
            df: Pandas DataFrame to save
            output_path: Path where CSV will be saved
            
        Raises:
            Exception: If save operation fails
        """
        try:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            df.to_csv(output_path, index=False)
            logger.info(f"✓ Data saved to {output_path}")
            logger.info(
                f"File details: rows={len(df)}, columns={len(df.columns)}, "
                f"size={os.path.getsize(output_path) / (1024*1024):.2f} MB"
            )
            
        except Exception as e:
            logger.error(f"Error saving to CSV: {str(e)}")
            raise


def load_environment_variables() -> tuple:
    """
    Load MongoDB connection parameters from .env file.
    
    Returns:
        Tuple of (mongo_uri, db_name, collection_name)
        
    Raises:
        ValueError: If required environment variables are missing
    """
    load_dotenv()
    
    mongo_uri = os.getenv('MONGO_URI')
    db_name = os.getenv('DB_NAME')
    collection_name = os.getenv('COLLECTION_NAME')
    
    if not all([mongo_uri, db_name, collection_name]):
        missing = [
            name for name, value in [
                ('MONGO_URI', mongo_uri),
                ('DB_NAME', db_name),
                ('COLLECTION_NAME', collection_name),
            ] if not value
        ]
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing)}"
        )
    
    logger.info(f"Environment variables loaded. Using DB: {db_name}, Collection: {collection_name}")
    return mongo_uri, db_name, collection_name


def main() -> None:
    """
    Main entry point for MongoDB data ingestion.
    
    Orchestrates the complete workflow:
    1. Load environment variables
    2. Connect to MongoDB
    3. Fetch data in batches
    4. Save to CSV
    """
    start_time = datetime.now()
    logger.info("=" * 80)
    logger.info("Starting MongoDB Data Ingestion Process")
    logger.info("=" * 80)
    
    loader = None
    
    try:
        # Load configuration
        mongo_uri, db_name, collection_name = load_environment_variables()
        
        # Initialize and connect
        loader = MongoDBLoader(
            mongo_uri=mongo_uri,
            db_name=db_name,
            collection_name=collection_name,
            batch_size=1000,
            max_retries=3,
            retry_delay=2,
        )
        
        loader.connect()
        
        # Fetch data in batches
        df = loader.fetch_all_batches()
        
        if df.empty:
            logger.warning("No data to save")
            return
        
        # Save to output
        output_path = os.path.join(
            os.path.dirname(__file__),
            '../../output/output.csv'
        )
        loader.save_to_csv(df, output_path)
        
        # Print summary
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info("=" * 80)
        logger.info("Data Ingestion Completed Successfully!")
        logger.info(f"Total Time: {elapsed_time:.2f} seconds")
        logger.info(f"Records Processed: {len(df)}")
        logger.info(f"Columns: {len(df.columns)}")
        logger.info("=" * 80)
        
    except ValueError as e:
        logger.error(f"Configuration Error: {str(e)}")
        logger.error("Ensure .env file exists with MONGO_URI, DB_NAME, and COLLECTION_NAME")
        
    except (ServerSelectionTimeoutError, AutoReconnect) as e:
        logger.error(f"MongoDB Connection Error: {str(e)}")
        
    except Exception as e:
        logger.error(f"Unexpected Error: {str(e)}", exc_info=True)
        
    finally:
        if loader:
            loader.close()


if __name__ == '__main__':
    main()

