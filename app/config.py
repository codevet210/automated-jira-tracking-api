from typing import Optional
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Jira ──────────────────────────────────────────────────
    jira_base_url: str
    jira_email: str
    jira_api_token: str
    jira_project_key: str
    jira_webhook_secret: Optional[str] = None
    jira_done_statuses: list[str] = ["Done", "Closed", "Resolved", "Complete"]

    @field_validator("jira_base_url")
    @classmethod
    def strip_slash(cls, v: str) -> str:
        return v.rstrip("/")

    # ── OpenAI ────────────────────────────────────────────────
    openai_api_key: str
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_batch_size: int = 100

    # ── ChromaDB ──────────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "jira_tickets"

    # ── Google Chat ───────────────────────────────────────────
    google_chat_webhook_url: Optional[str] = None

    # ── Email (SMTP) ──────────────────────────────────────────
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_username: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_from_address: Optional[str] = None
    notification_email: Optional[str] = None

    # ── Server ────────────────────────────────────────────────
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    log_level: str = "INFO"

    # ── Search / Agent ────────────────────────────────────────
    search_top_k: int = 5
    search_llm_rerank: bool = True

    # Maximum notifications kept in the in-memory feed
    notification_history_limit: int = 100


settings = Settings()  # type: ignore[call-arg]
