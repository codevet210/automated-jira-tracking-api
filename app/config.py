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

    # ── Email delivery webhook (Zapier / Make.com) ───────────
    # Paste the webhook URL from your Zapier Zap or Make.com scenario here.
    # Recipients are pulled from the SQLite users table (notify_on_done=True).
    notification_webhook_url: Optional[str] = None

    # ── Google OAuth ──────────────────────────────────────────
    # console.cloud.google.com → APIs & Services → Credentials → OAuth 2.0 Client ID
    google_client_id: str = ""
    google_client_secret: str = ""
    google_redirect_uri: str = "http://localhost:8000/api/auth/callback"
    frontend_url: str = "http://localhost:5173"

    # ── JWT ───────────────────────────────────────────────────
    # Generate with: python -c "import secrets; print(secrets.token_hex(32))"
    jwt_secret: str = "change-me-in-production"
    jwt_expiry_days: int = 7

    # ── Server ────────────────────────────────────────────────
    server_host: str = "0.0.0.0"
    server_port: int = 8000
    log_level: str = "INFO"

    # ── Search / Agent ────────────────────────────────────────
    search_top_k: int = 5
    search_llm_rerank: bool = True

    # Maximum notifications kept in the in-memory dashboard feed
    notification_history_limit: int = 100


settings = Settings()  # type: ignore[call-arg]
