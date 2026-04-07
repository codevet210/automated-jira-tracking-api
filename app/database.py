import logging
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

logger = logging.getLogger(__name__)

# Ensure the data directory exists before creating the DB file
Path("./data").mkdir(parents=True, exist_ok=True)

DATABASE_URL = "sqlite:///./data/users.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # required for SQLite + FastAPI
    echo=False,
)

# Enable WAL mode for better concurrent read performance
@event.listens_for(engine, "connect")
def set_wal_mode(connection, _):
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    """FastAPI dependency that yields a database session."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _migrate_users_table(conn) -> None:
    """SQLite: drop legacy google_id NOT NULL column via rebuild; ensure password_hash exists."""
    cols = {row[1] for row in conn.execute(text("PRAGMA table_info(users)")).fetchall()}
    if not cols:
        return
    if "google_id" in cols:
        pw_src = "password_hash" if "password_hash" in cols else "NULL"
        logger.info("Migration: rebuilding users table (email/password auth, no google_id)")
        conn.execute(
            text(
                """
                CREATE TABLE users__new (
                    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
                    email VARCHAR NOT NULL,
                    password_hash VARCHAR,
                    name VARCHAR NOT NULL,
                    picture VARCHAR,
                    notify_on_done BOOLEAN NOT NULL DEFAULT 1,
                    created_at DATETIME NOT NULL,
                    last_login_at DATETIME NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                f"""
                INSERT INTO users__new
                    (id, email, password_hash, name, picture, notify_on_done, created_at, last_login_at)
                SELECT
                    id, email, {pw_src}, name, picture, notify_on_done, created_at, last_login_at
                FROM users
                """
            )
        )
        conn.execute(text("DROP TABLE users"))
        conn.execute(text("ALTER TABLE users__new RENAME TO users"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email ON users (email)"))
        return
    if "password_hash" not in cols:
        conn.execute(text("ALTER TABLE users ADD COLUMN password_hash VARCHAR"))
        logger.info("Migration: added users.password_hash")


def init_db() -> None:
    """Create all tables. Called once at application startup."""
    from . import models  # noqa: F401 — ensures models are registered
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        tables = {
            row[0]
            for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'")).fetchall()
        }
        if "users" in tables:
            _migrate_users_table(conn)
    logger.info("Database initialised: %s", DATABASE_URL)
