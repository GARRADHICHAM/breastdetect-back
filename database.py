# app/database.py
import pymongo
import os
import ssl
from bson.objectid import ObjectId
import time
from functools import wraps
from urllib.parse import urlparse
from dotenv import load_dotenv

load_dotenv()

# Single source of truth for the DB credentials. To rotate the password,
# edit MONGODB_URI in .env — nothing in this file needs to change.
MONGODB_URI = os.getenv("MONGODB_URI") or os.getenv("DATABASE_URL")
if not MONGODB_URI:
    raise RuntimeError(
        "MONGODB_URI is not set. Add it to breastdetect-back/.env "
        "(mongodb+srv://<user>:<password>@cluster0.fu6rmsb.mongodb.net/mammogram_db?retryWrites=true&w=majority)"
    )

_parsed_uri = urlparse(MONGODB_URI)
MONGODB_USER = _parsed_uri.username
MONGODB_PASSWORD = _parsed_uri.password

class DatabaseManager:
    def __init__(self):
        self.client = None
        self.db = None
        self.max_retries = 3
        self.retry_delay = 1
        self._connect()
    
    def _connect(self):
        """Establish MongoDB connection with multiple fallback strategies"""
        connection_strategies = [
            self._strategy_render_compatible,
            self._strategy_minimal_ssl,
            self._strategy_no_ssl_verification,
            self._strategy_environment_variable,
            self._strategy_direct_connection
        ]
        
        for i, strategy in enumerate(connection_strategies, 1):
            try:
                print(f"Attempting connection strategy {i}...")
                self.client = strategy()
                
                # Test the connection
                self.client.admin.command('ping')
                self.db = self.client["mammogram_db"]
                
                print(f"✅ Successfully connected with strategy {i}")
                return
                
            except Exception as e:
                print(f"❌ Strategy {i} failed: {e}")
                if self.client:
                    self.client.close()
                    self.client = None
                continue
        
        raise ConnectionError("❌ All MongoDB connection strategies failed!")
    
    def _strategy_render_compatible(self):
        """Strategy 1: Render-compatible connection (recommended)"""
        return pymongo.MongoClient(
            MONGODB_URI,
            tls=True,
            tlsAllowInvalidCertificates=True,
            serverSelectionTimeoutMS=10000,  # Reduced timeout
            connectTimeoutMS=10000,
            socketTimeoutMS=10000,
            maxPoolSize=5,  # Reduced pool size
            minPoolSize=1,
            retryWrites=True,
            w="majority"
        )
    
    def _strategy_minimal_ssl(self):
        """Strategy 2: Minimal SSL configuration"""
        return pymongo.MongoClient(
            MONGODB_URI,
            ssl=True,
            ssl_cert_reqs=ssl.CERT_NONE,
            ssl_match_hostname=False,
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=10000
        )
    
    def _strategy_no_ssl_verification(self):
        """Strategy 3: Disable SSL verification (for testing)"""
        return pymongo.MongoClient(
            MONGODB_URI,
            tls=True,
            tlsAllowInvalidCertificates=True,
            tlsAllowInvalidHostnames=True,
            tlsInsecure=False,  # Changed to False
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=10000
        )
    
    def _strategy_environment_variable(self):
        """Strategy 4: Environment variable connection"""
        return pymongo.MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=10000
        )

    def _strategy_direct_connection(self):
        """Strategy 5: Direct connection without SRV"""
        direct_uri = (
            f"mongodb://{MONGODB_USER}:{MONGODB_PASSWORD}@"
            "ac-3lajn63-shard-00-00.fu6rmsb.mongodb.net:27017,"
            "ac-3lajn63-shard-00-01.fu6rmsb.mongodb.net:27017,"
            "ac-3lajn63-shard-00-02.fu6rmsb.mongodb.net:27017/"
            "mammogram_db?ssl=true&replicaSet=atlas-qcxhln-shard-0&authSource=admin"
        )
        return pymongo.MongoClient(
            direct_uri,
            ssl=True,
            ssl_cert_reqs=ssl.CERT_NONE,
            ssl_match_hostname=False,
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=10000
        )
    
    def _ensure_connection(self):
        """Ensure we have a valid connection, reconnect if needed"""
        try:
            if self.client is None:
                self._connect()
                return
                
            # Test current connection
            self.client.admin.command('ping')
            
        except Exception as e:
            print(f"Connection lost, reconnecting... Error: {e}")
            if self.client:
                self.client.close()
            self._connect()
    
    def with_retry(self, operation, *args, **kwargs):
        """Execute database operation with retry logic"""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                self._ensure_connection()
                return operation(*args, **kwargs)
                
            except Exception as e:
                last_exception = e
                print(f"Database operation failed (attempt {attempt + 1}/{self.max_retries}): {e}")
                
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff
                    if self.client:
                        self.client.close()
                    self.client = None
                    continue
                else:
                    break
        
        raise last_exception
    
    def get_collection(self, collection_name):
        """Get a collection with connection verification"""
        self._ensure_connection()
        return self.db[collection_name]

# Create global database manager instance
db_manager = DatabaseManager()

# Collection getters with retry logic
def get_users_collection():
    return db_manager.with_retry(lambda: db_manager.get_collection("users"))

def get_images_collection():
    return db_manager.with_retry(lambda: db_manager.get_collection("images"))

def get_annotations_collection():
    return db_manager.with_retry(lambda: db_manager.get_collection("annotations"))

def get_database():
    db_manager._ensure_connection()
    return db_manager.db

# Option 2: Define variables for direct import (not recommended for connection pooling, but for compatibility)
images_collection = get_images_collection()
annotations_collection = get_annotations_collection()
users_collection = get_users_collection()

# Health check function
def check_database_connection():
    try:
        db_manager._ensure_connection()
        return True
    except Exception as e:
        print(f"Database connection check failed: {e}")
        return False

# Schemas remain the same
IMAGES_SCHEMA = """
{
  "_id": ObjectId,
  "original_path": String,  # S3 path
  "mask_path": String,      # AI-generated mask S3 path
  "confirmed_mask_path": String,  # Doctor-confirmed mask S3 path
  "birads_score": Number,
  "lesion_type": String,
  "uploaded_by": String,
  "uploaded_at": Date,
  "status": String,  # "pending", "annotated", "confirmed"
  "confirmed_by": String,
  "confirmed_at": Date
}
"""

ANNOTATIONS_SCHEMA = """
{
  "_id": ObjectId,
  "image_id": String,
  "mask_path": String,
  "birads_score": Number,
  "lesion_type": String,
  "annotated_by": String,
  "annotated_at": Date
}
"""