import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()  # Local dev only; .env is excluded from Docker image


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "dummy")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL", "")
    port: int = int(os.getenv("PORT", "8000"))
    chat_model: str = "claude-haiku-5.5"
    catalog_path: str = "data/shl_product_catalog.json"
    stage1_timeout_sec: float = 12.0
    stage2_timeout_sec: float = 14.0
    max_candidates_for_stage2: int = 35


settings = Settings()