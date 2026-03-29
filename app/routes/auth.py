import logging
from datetime import datetime, timezone
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from ..auth import create_access_token, get_current_user
from ..config import settings
from ..database import get_db
from ..models import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])

_GOOGLE_AUTH_URL   = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL  = "https://oauth2.googleapis.com/token"
_GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
_SCOPES = "openid email profile"


# ── Step 1: redirect to Google ────────────────────────────────────────────────

@router.get("/google", summary="Initiate Google OAuth login")
async def login_with_google():
    """Redirect the browser to Google's OAuth consent screen."""
    params = {
        "client_id":     settings.google_client_id,
        "redirect_uri":  settings.google_redirect_uri,
        "response_type": "code",
        "scope":         _SCOPES,
        "access_type":   "online",
        "prompt":        "select_account",
    }
    return RedirectResponse(f"{_GOOGLE_AUTH_URL}?{urlencode(params)}")


# ── Step 2: handle callback ───────────────────────────────────────────────────

@router.get("/callback", summary="Google OAuth callback")
async def auth_callback(
    code: str = Query(..., description="Authorization code from Google"),
    db: Session = Depends(get_db),
):
    """
    Exchange the authorization code for an access token, fetch user info,
    create/update the user in SQLite, issue a JWT, and redirect to the frontend.
    """
    async with httpx.AsyncClient(timeout=15) as client:
        # Exchange code → access token
        token_resp = await client.post(
            _GOOGLE_TOKEN_URL,
            data={
                "client_id":     settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "code":          code,
                "redirect_uri":  settings.google_redirect_uri,
                "grant_type":    "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            logger.error("Google token exchange failed: %s", token_resp.text)
            raise HTTPException(status_code=400, detail="Google token exchange failed")

        access_token = token_resp.json().get("access_token")
        if not access_token:
            raise HTTPException(status_code=400, detail="No access token in Google response")

        # Fetch user profile
        userinfo_resp = await client.get(
            _GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if userinfo_resp.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to fetch Google user info")

        userinfo = userinfo_resp.json()

    google_id = userinfo.get("id")
    email     = userinfo.get("email")
    if not google_id or not email:
        raise HTTPException(status_code=400, detail="Incomplete user info from Google")

    name    = userinfo.get("name", email)
    picture = userinfo.get("picture", "")

    # Upsert user in SQLite
    user = db.query(User).filter(User.google_id == google_id).first()
    if user:
        user.last_login_at = datetime.now(timezone.utc)
        user.name    = name
        user.picture = picture
    else:
        user = User(google_id=google_id, email=email, name=name, picture=picture)
        db.add(user)
        logger.info("New user registered: %s (%s)", name, email)

    db.commit()
    db.refresh(user)

    jwt_token = create_access_token(user.id, user.email, user.name)
    frontend_url = settings.frontend_url.rstrip("/")
    return RedirectResponse(f"{frontend_url}?token={jwt_token}")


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
