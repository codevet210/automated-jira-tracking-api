import logging
import re
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ..auth import create_access_token, get_current_user, hash_password, verify_password
from ..database import get_db
from ..models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_email(email: str) -> str:
    return email.strip().lower()


class RegisterBody(BaseModel):
    email: str = Field(..., max_length=320)
    password: str = Field(..., min_length=8, max_length=128)
    name: str | None = Field(None, max_length=200)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        v = _normalize_email(v)
        if not _EMAIL_RE.match(v):
            raise ValueError("Invalid email address")
        return v


class LoginBody(BaseModel):
    email: str = Field(..., max_length=320)
    password: str = Field(..., max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        v = _normalize_email(v)
        if not _EMAIL_RE.match(v):
            raise ValueError("Invalid email address")
        return v


@router.post("/register", summary="Create account or set password for a legacy row")
async def register(body: RegisterBody, db: Session = Depends(get_db)):
    email = body.email
    existing = db.query(User).filter(User.email == email).first()
    h = hash_password(body.password)
    now = datetime.now(timezone.utc)

    if existing:
        if existing.password_hash:
            raise HTTPException(status_code=400, detail="Email already registered")
        existing.password_hash = h
        existing.name = (body.name or existing.name or email.split("@")[0]).strip()
        existing.last_login_at = now
        db.commit()
        db.refresh(existing)
        user = existing
        logger.info("Password set for existing user: %s", email)
    else:
        name = (body.name or email.split("@")[0]).strip()
        user = User(email=email, password_hash=h, name=name)
        db.add(user)
        db.commit()
        db.refresh(user)
        logger.info("New user registered: %s (%s)", name, email)

    token = create_access_token(user.id, user.email, user.name)
    return {"access_token": token, "token_type": "bearer", "user": user.to_dict()}


@router.post("/login", summary="Sign in with email and password")
async def login(body: LoginBody, db: Session = Depends(get_db)):
    email = body.email
    user = db.query(User).filter(User.email == email).first()
    if not user or not user.password_hash or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email, user.name)
    return {"access_token": token, "token_type": "bearer", "user": user.to_dict()}


# ── Current user ──────────────────────────────────────────────────────────────

@router.get("/me", summary="Get current user")
async def get_me(current_user: User = Depends(get_current_user)):
    return current_user.to_dict()


@router.patch("/me/notify", summary="Toggle Done-notification emails")
async def update_notification_pref(
    enabled: bool = Query(..., description="true to receive Done emails, false to opt out"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Enable or disable email notifications for this user."""
    current_user.notify_on_done = enabled
    db.commit()
    logger.info(
        "User %s notification preference → %s", current_user.email, enabled
    )
    return {"notify_on_done": current_user.notify_on_done}


@router.post("/logout", summary="Logout (client discards token)")
async def logout():
    """
    JWT is stateless — logging out just means the client drops the token.
    This endpoint exists for explicitness and future blacklist support.
    """
    return {"message": "Logged out successfully"}


# ── Admin: list users (useful during dev) ────────────────────────────────────

@router.get("/users", summary="List all registered users")
async def list_users(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    users = db.query(User).all()
    return {"total": len(users), "users": [u.to_dict() for u in users]}
