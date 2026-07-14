"""
Core application configuration using Pydantic settings management.
All values configurable via environment variables or .env file.
"""
from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # App
    APP_NAME: str = "UP NGO Certificate System"
    DEBUG: bool = False
    SECRET_KEY: str = "change-this-in-production"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://ngo_user:password@db:5432/ngo_certificates"
    MONGO_URI: str = "mongodb://mongo:27017/ngo_certificates"

    # Storage
    UPLOAD_DIR: str = "/data/uploads"
    MAX_UPLOAD_SIZE_MB: int = 20

    # OCR
    TESSERACT_CMD: str = "/usr/bin/tesseract"
    PADDLE_OCR_LANG: str = "en"
    EASY_OCR_LANGS: List[str] = ["en", "hi"]

    # AI Models
    LAYOUTLM_MODEL: str = "microsoft/layoutlmv3-base"
    DONUT_MODEL: str = "naver-clova-ix/donut-base"
    TROCR_MODEL: str = "microsoft/trocr-base-handwritten"
    INDIC_NER_MODEL: str = "ai4bharat/indic-ner"

    # CORS
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "https://yourdomain.com"]

    # Confidence thresholds
    VERIFICATION_MIN_CONFIDENCE: float = 0.70
    EXTRACTION_LOW_CONFIDENCE_THRESHOLD: float = 0.75

    # Security
    API_KEY_HEADER: str = "X-API-Key"
    RATE_LIMIT_PER_MINUTE: int = 30

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()