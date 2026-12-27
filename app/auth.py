# --- Imports ---
from datetime import datetime, timedelta, timezone
import hmac
import os

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
import jwt
from jwt import InvalidTokenError


# --- Auth Scheme ---
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/token")


# --- Configuration Helpers ---
def get_jwt_secret() -> str:
    return os.getenv("JWT_SECRET", "dev-insecure-change-me-in-env")


def get_jwt_algorithm() -> str:
    return os.getenv("JWT_ALGORITHM", "HS256")


def get_jwt_expire_minutes() -> int:
    return int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


def get_demo_user() -> str:
    return os.getenv("DEMO_USER", "admin")


def get_demo_pass() -> str:
    return os.getenv("DEMO_PASS", "migraguard-demo")


def get_webhook_secret() -> str:
    return os.getenv("WEBHOOK_SECRET", "dev-webhook-secret")


# --- Credential & Token Helpers ---
def authenticate_user(username: str, password: str) -> bool:
    user_ok = hmac.compare_digest(username, get_demo_user())
    pass_ok = hmac.compare_digest(password, get_demo_pass())
    return user_ok and pass_ok


def create_access_token(subject: str, expires_minutes: int | None = None) -> str:
    minutes = expires_minutes if expires_minutes is not None else get_jwt_expire_minutes()
    expire_at = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    payload = {"sub": subject, "exp": expire_at}
    return jwt.encode(payload, get_jwt_secret(), algorithm=get_jwt_algorithm())


def verify_access_token(token: str = Depends(oauth2_scheme)) -> str:
    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[get_jwt_algorithm()],
        )
        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject:
            raise credentials_error
        return subject
    except InvalidTokenError as exc:
        raise credentials_error from exc


def verify_webhook_secret(
    x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
) -> None:
    if not x_webhook_secret or not hmac.compare_digest(x_webhook_secret, get_webhook_secret()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook secret",
        )
