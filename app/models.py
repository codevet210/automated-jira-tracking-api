from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Integer, String

from .database import Base


def _utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id             = Column(Integer, primary_key=True, index=True)
    google_id      = Column(String,  unique=True, index=True, nullable=False)
    email          = Column(String,  unique=True, index=True, nullable=False)
    name           = Column(String,  nullable=False)
    picture        = Column(String,  nullable=True)
    notify_on_done = Column(Boolean, default=True,  nullable=False)
    created_at     = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at  = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id":             self.id,
            "email":          self.email,
            "name":           self.name,
            "picture":        self.picture,
            "notify_on_done": self.notify_on_done,
            "created_at":     self.created_at.isoformat() if self.created_at else None,
            "last_login_at":  self.last_login_at.isoformat() if self.last_login_at else None,
        }
