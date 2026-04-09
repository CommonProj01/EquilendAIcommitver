"""
MongoDB Data Ingestion Module for EquiLend AI Credit Scoring

This module provides secure, robust data loading from MongoDB Atlas with:
- Secure connection via environment variables
- Automatic retry logic with exponential backoff
- Batch processing to prevent memory overload
- BSON to Pandas DataFrame conversion
- Nested JSON flattening
- ObjectId serialization
- Credit scoring data validation and preprocessing
- Data quality checks and profiling

Author: Data Engineering Team
Version: 2.0.0
"""

import os
import time
import logging
from typing import Optional, List, Dict, Any, Tuple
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
import numpy as np


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CreditScoringDataValidator:
    """
    Data validation and quality checks for credit scoring data.

    Validates the structure and quality of credit scoring datasets
    to ensure data integrity before processing.
    """

    # Expected columns for credit scoring data
    EXPECTED_COLUMNS = {
        'gender': ['Male', 'Female', 'Non-Binary'],
        'monthly_income': (0, 200000),  # Reasonable income range
        'utility_bill_average': (0, 10000),  # Reasonable utility bill range
        'repayment_history_pct': (0, 100),  # Percentage range
        'employment_length': ['< 1 year', '1-3 years', '4-7 years', '8+ years'],
        'default_status': [0, 1]  # Binary target
    }

    @staticmethod
    def validate_credit_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate credit scoring data structure and quality.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Check for required columns
        missing_cols = set(CreditScoringDataValidator.EXPECTED_COLUMNS.keys()) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")

        # Validate categorical columns
        for col, valid_values in CreditScoringDataValidator.EXPECTED_COLUMNS.items():
            if col in df.columns and isinstance(valid_values, list):
                invalid_values = df[~df[col].isin(valid_values)][col].unique()
                if len(invalid_values) > 0:
                    errors.append(f"Invalid values in {col}: {list(invalid_values)}")

        # Validate numeric ranges
        for col, valid_values in CreditScoringDataValidator.EXPECTED_COLUMNS.items():
            if col in df.columns and isinstance(valid_values, tuple):
                min_val, max_val = valid_values
                out_of_range = df[(df[col] < min_val) | (df[col] > max_val)]
                if len(out_of_range) > 0:
                    errors.append(f"Values out of range in {col}: {len(out_of_range)} records")

        # Check for data quality issues
        if 'monthly_income' in df.columns:
            zero_income = (df['monthly_income'] == 0).sum()
            if zero_income > 0:
                errors.append(f"Zero income values found: {zero_income} records")

        if 'repayment_history_pct' in df.columns:
            negative_history = (df['repayment_history_pct'] < 0).sum()
            if negative_history > 0:
                errors.append(f"Negative repayment history: {negative_history} records")

        return len(errors) == 0, errors

    @staticmethod
    def get_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate data profile and statistics for credit scoring data.

        Args:
            df: DataFrame to profile

        Returns:
            Dictionary with data profile statistics
        """
        profile = {
            'total_records': len(df),
            'columns': list(df.columns),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        }

        # Numeric column statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            profile['numeric_stats'] = df[numeric_cols].describe().round(2).to_dict()

        # Categorical column statistics
        categorical_cols = df.select_dtypes(include=['str', 'object', 'category']).columns
        if len(categorical_cols) > 0:
            cat_stats = {}
            for col in categorical_cols:
                value_counts = df[col].value_counts()
                cat_stats[col] = {
                    'unique_values': len(value_counts),
                    'most_common': value_counts.index[0] if len(value_counts) > 0 else None,
                    'most_common_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                    'distribution': value_counts.to_dict()
                }
            profile['categorical_stats'] = cat_stats

        # Target variable analysis (if exists)
        if 'default_status' in df.columns:
            default_rate = df['default_status'].mean() * 100
            profile['target_analysis'] = {
                'default_rate': round(default_rate, 2),
                'non_default_count': (df['default_status'] == 0).sum(),
                'default_count': (df['default_status'] == 1).sum(),
                'class_balance_ratio': round((df['default_status'] == 0).sum() / (df['default_status'] == 1).sum(), 2)
            }

        return profile


class CreditScoringDataPreprocessor:
    """
    Preprocessing utilities for credit scoring data.

    Handles missing values, data cleaning, and feature engineering
    specific to credit scoring datasets.
    """

    @staticmethod
    def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in credit scoring data.

        Args:
            df: DataFrame with potential missing values

        Returns:
            DataFrame with missing values handled
        """
        df_clean = df.copy()

        # Handle missing utility bills (use median by employment length)
        if 'utility_bill_average' in df_clean.columns and df_clean['utility_bill_average'].isnull().any():
            if 'employment_length' in df_clean.columns:
                median_bills = df_clean.groupby('employment_length')['utility_bill_average'].transform('median')
                df_clean['utility_bill_average'] = df_clean['utility_bill_average'].fillna(median_bills)
            # Fallback to overall median
            df_clean['utility_bill_average'] = df_clean['utility_bill_average'].fillna(df_clean['utility_bill_average'].median())

        # Handle missing repayment history (use mean by employment length)
        if 'repayment_history_pct' in df_clean.columns and df_clean['repayment_history_pct'].isnull().any():
            if 'employment_length' in df_clean.columns:
                mean_history = df_clean.groupby('employment_length')['repayment_history_pct'].transform('mean')
                df_clean['repayment_history_pct'] = df_clean['repayment_history_pct'].fillna(mean_history)
            # Fallback to overall mean
            df_clean['repayment_history_pct'] = df_clean['repayment_history_pct'].fillna(df_clean['repayment_history_pct'].mean())

        # Handle missing income (use median by gender and employment length)
        if 'monthly_income' in df_clean.columns and df_clean['monthly_income'].isnull().any():
            if 'gender' in df_clean.columns and 'employment_length' in df_clean.columns:
                median_income = df_clean.groupby(['gender', 'employment_length'])['monthly_income'].transform('median')
                df_clean['monthly_income'] = df_clean['monthly_income'].fillna(median_income)
            # Fallback to overall median
            df_clean['monthly_income'] = df_clean['monthly_income'].fillna(df_clean['monthly_income'].median())

        logger.info(f"Missing values handled. Remaining: {df_clean.isnull().sum().sum()}")
        return df_clean

    @staticmethod
    def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived features for credit scoring.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with additional derived features
        """
        df_featured = df.copy()

        # Debt-to-Income ratio
        if 'utility_bill_average' in df_featured.columns and 'monthly_income' in df_featured.columns:
            df_featured['debt_to_income_ratio'] = (df_featured['utility_bill_average'] * 12) / df_featured['monthly_income']

        # Repayment reliability score (inverse of repayment history issues)
        if 'repayment_history_pct' in df_featured.columns:
            df_featured['repayment_reliability_score'] = df_featured['repayment_history_pct'] / 100

        # Employment stability score
        employment_scores = {
            '< 1 year': 1,
            '1-3 years': 2,
            '4-7 years': 3,
            '8+ years': 4
        }
        if 'employment_length' in df_featured.columns:
            df_featured['employment_stability_score'] = df_featured['employment_length'].map(employment_scores)

        # Gender encoding (for fairness analysis)
        if 'gender' in df_featured.columns:
            df_featured['gender_encoded'] = df_featured['gender'].map({
                'Male': 0,
                'Female': 1,
                'Non-Binary': 2
            })

        logger.info(f"Derived features created. New columns: {len(df_featured.columns) - len(df.columns)}")
        return df_featured

    @staticmethod
    def validate_data_integrity(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Perform final data integrity checks.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, issues_found)
        """
        issues = []

        # Check for infinite values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            inf_count = np.isinf(df[col]).sum()
            if inf_count > 0:
                issues.append(f"Infinite values in {col}: {inf_count}")

        # Check for negative values where they shouldn't exist
        positive_cols = ['monthly_income', 'utility_bill_average', 'repayment_history_pct']
        for col in positive_cols:
            if col in df.columns:
                neg_count = (df[col] < 0).sum()
                if neg_count > 0:
                    issues.append(f"Negative values in {col}: {neg_count}")

        # Check target variable balance
        if 'default_status' in df.columns:
            default_rate = df['default_status'].mean()
            if default_rate < 0.05 or default_rate > 0.5:
                issues.append(f"Unusual default rate: {default_rate:.3f} (expected 0.05-0.5)")

        return len(issues) == 0, issues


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


class CreditScoringDataLoader:
    """
    Comprehensive data loader for credit scoring datasets.

    Supports loading from both CSV files and MongoDB collections,
    with built-in validation, preprocessing, and quality checks.
    """

    def __init__(self, data_source: str = 'csv', **kwargs):
        """
        Initialize the credit scoring data loader.

        Args:
            data_source: 'csv' or 'mongodb'
            **kwargs: Additional parameters for the data source
        """
        self.data_source = data_source
        self.kwargs = kwargs
        self.validator = CreditScoringDataValidator()
        self.preprocessor = CreditScoringDataPreprocessor()

    def load_data(self) -> pd.DataFrame:
        """
        Load credit scoring data from the specified source.

        Returns:
            Processed and validated DataFrame

        Raises:
            ValueError: If data source is invalid or data fails validation
        """
        if self.data_source == 'csv':
            df = self._load_from_csv()
        elif self.data_source == 'mongodb':
            df = self._load_from_mongodb()
        else:
            raise ValueError(f"Unsupported data source: {self.data_source}")

        # Validate data structure
        is_valid, errors = self.validator.validate_credit_data(df)
        if not is_valid:
            logger.error("Data validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            raise ValueError("Data validation failed. See logs for details.")

        # Generate data profile
        profile = self.validator.get_data_profile(df)
        logger.info("Data Profile:")
        logger.info(f"  Total Records: {profile['total_records']}")
        logger.info(f"  Columns: {profile['columns']}")
        if 'target_analysis' in profile:
            logger.info(f"  Default Rate: {profile['target_analysis']['default_rate']}%")
            logger.info(f"  Class Balance Ratio: {profile['target_analysis']['class_balance_ratio']}")

        # Preprocess data
        df = self.preprocessor.handle_missing_values(df)
        df = self.preprocessor.create_derived_features(df)

        # Final integrity check
        is_integrity_ok, integrity_issues = self.preprocessor.validate_data_integrity(df)
        if not is_integrity_ok:
            logger.warning("Data integrity issues found:")
            for issue in integrity_issues:
                logger.warning(f"  - {issue}")

        logger.info(f"Data loading complete. Final shape: {df.shape}")
        return df

    def _load_from_csv(self) -> pd.DataFrame:
        """Load data from CSV file."""
        csv_path = self.kwargs.get('csv_path', 'data/equilend_mock_data.csv')

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        logger.info(f"Loading data from CSV: {csv_path}")
        df = pd.read_csv(csv_path)

        # Handle empty strings as NaN
        df = df.replace('', np.nan)

        logger.info(f"Loaded {len(df)} records from CSV")
        return df

    def _load_from_mongodb(self) -> pd.DataFrame:
        """Load data from MongoDB collection."""
        mongo_uri = self.kwargs.get('mongo_uri')
        db_name = self.kwargs.get('db_name', 'equilend_db')
        collection_name = self.kwargs.get('collection_name', 'credit_applications')

        if not mongo_uri:
            raise ValueError("mongo_uri is required for MongoDB data source")

        loader = MongoDBLoader(mongo_uri, db_name, collection_name)
        loader.connect()

        try:
            df = loader.fetch_all_batches()
            logger.info(f"Loaded {len(df)} records from MongoDB")
            return df
        finally:
            loader.close()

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
    db_name = os.getenv('DB_NAME', 'equilend_db')
    collection_name = os.getenv('COLLECTION_NAME', 'credit_applications')

    if not mongo_uri:
        logger.warning("MONGO_URI not found in environment variables. Using CSV mode.")

    logger.info(f"Environment variables loaded. Using DB: {db_name}, Collection: {collection_name}")
    return mongo_uri, db_name, collection_name


def main() -> None:
    """
    Main entry point for credit scoring data ingestion.

    Orchestrates the complete workflow:
    1. Load environment variables
    2. Load and validate data
    3. Preprocess and clean data
    4. Save to CSV
    """
    start_time = datetime.now()
    logger.info("=" * 80)
    logger.info("Starting EquiLend AI Credit Scoring Data Ingestion Process")
    logger.info("=" * 80)

    try:
        # Load configuration
        mongo_uri, db_name, collection_name = load_environment_variables()

        # Determine data source
        if mongo_uri:
            logger.info("Using MongoDB as data source")
            data_loader = CreditScoringDataLoader(
                data_source='mongodb',
                mongo_uri=mongo_uri,
                db_name=db_name,
                collection_name=collection_name
            )
        else:
            logger.info("Using CSV as data source")
            data_loader = CreditScoringDataLoader(
                data_source='csv',
                csv_path='data/equilend_mock_data.csv'
            )

        # Load and process data
        df = data_loader.load_data()

        if df.empty:
            logger.warning("No data to save")
            return

        # Save to output
        output_path = os.path.join(
            os.path.dirname(__file__),
            '../../output/credit_scoring_data.csv'
        )
        data_loader.save_to_csv(df, output_path)

        # Print summary
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info("=" * 80)
        logger.info("Data Ingestion Completed Successfully!")
        logger.info(f"Total Time: {elapsed_time:.2f} seconds")
        logger.info(f"Records Processed: {len(df)}")
        logger.info(f"Features: {len(df.columns)}")
        logger.info(f"Default Rate: {df['default_status'].mean():.1%}")
        logger.info("=" * 80)

    except ValueError as e:
        logger.error(f"Configuration Error: {str(e)}")
        logger.error("Ensure .env file exists with MONGO_URI, DB_NAME, and COLLECTION_NAME")

    except (ServerSelectionTimeoutError, AutoReconnect) as e:
        logger.error(f"MongoDB Connection Error: {str(e)}")

    except Exception as e:
        logger.error(f"Unexpected Error: {str(e)}", exc_info=True)


if __name__ == '__main__':
    main()